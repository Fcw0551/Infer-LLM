#include "../../include/models/Qwen3.hpp"

std::expected<Graph, std::error_code> Qwen3Model::build_graph(GraphContext& g_ctx) const {
    return build_decoder_graph(g_ctx, true, false);
}

std::expected<Graph, std::error_code> ModelBase::build_decoder_graph(
    GraphContext& g_ctx, bool normalize_qk, bool interleaved_rope) const {
	Graph g; // 后面返回出去tensor的生命依旧被引用，只有全部被析构的时候才没

	const uint32_t n_embd_head_k = _hparams.n_embd_head_k; // 每个头的维度
	const uint32_t n_embd_head_v = _hparams.n_embd_head_v; // 每个头的维度
	const uint32_t n_head = _hparams.n_head;		   // 头数
	const uint32_t n_head_kv = _hparams.n_head_kv;		//GQA

	// 输入
	Tensor *input_token = g_ctx.get_input_tokens();
	Tensor *inp_pos = g_ctx.get_input_pos();
	g.mark_input(input_token);
	g.mark_input(inp_pos);

	Tensor *token_embd = _weights.token_embd;

	Tensor *inpL = OpFactory::embedding(g, token_embd, input_token); // embedding  inpL=input to the layer(当前层输入)

	//rope表
    auto r = g_ctx.get_rope_theta_table(
        _hparams.rope_theta,   // 1000000.0f
        _hparams.n_embd_head_k,     // 128
        _hparams.n_ctx_train   // 32768
    );
	if(!r){
		return std::unexpected(r.error());
	}
	auto rope_theta_table=*r;

	//attention 所需要的参数
	int64_t n_tokens = inp_pos->dims[0];
	
	AttnParams ap;
	ap.n_head = n_head;						          // 16
	ap.n_head_kv = n_head_kv;					      // 8
	ap.head_dim = n_embd_head_k;					  // 128
	ap.scale = 1.0f / std::sqrt(float(n_embd_head_k));  // 1/sqrt(128)
	ap.causal = true;									      // Prefill 阶段开启
	ap.sliding_window = g_ctx.attention_window;			    // 保留最近多少个 Token 的 KV
	ap.attention_sink_tokens = g_ctx.attention_sink_tokens; // 额外保留最开头多少个 Token 的 KV

	for (size_t i = 0; i < _hparams.n_layer; i++){
		// transfomer
		
		//先保存后续要残差
		Tensor* inpSA=inpL;

		// rms_norm
		Tensor *cur = OpFactory::rms_norm(g, inpL, _weights.layers[i].attn_norm, _hparams.rms_norm_eps, "attn_norm_" + std::to_string(i));

		// x*Wq  x*Wk  x*Wv
		Tensor *q = OpFactory::mul_mat(g, _weights.layers[i].wq, cur, "q_proj" + std::to_string(i));
		Tensor *k = OpFactory::mul_mat(g, _weights.layers[i].wk, cur, "k_proj" + std::to_string(i));
		Tensor *v = OpFactory::mul_mat(g, _weights.layers[i].wv, cur, "v_proj" + std::to_string(i));
		
		// q_norm k_norm v->reshape
		Tensor *q_reshape = OpFactory::reshape(g, q, {n_embd_head_k, n_head, n_tokens, 1}, "q_reshape_" + std::to_string(i));
		Tensor *k_reshape = OpFactory::reshape(g, k, {n_embd_head_k, n_head_kv, n_tokens, 1}, "k_reshape_" + std::to_string(i));
		Tensor *v_reshape = OpFactory::reshape(g, v, {n_embd_head_v, n_head_kv, n_tokens, 1}, "v_reshape_" + std::to_string(i));

		if (normalize_qk) {
            q_reshape = OpFactory::rms_norm(g, q_reshape, _weights.layers[i].attn_q_norm, _hparams.rms_norm_eps, "attn_q_norm_" + std::to_string(i));
            k_reshape = OpFactory::rms_norm(g, k_reshape, _weights.layers[i].attn_k_norm, _hparams.rms_norm_eps, "attn_k_norm_" + std::to_string(i));
        }

        Tensor *q_rope = OpFactory::rope(g, q_reshape, inp_pos, rope_theta_table, "rope_q_" + std::to_string(i), interleaved_rope);
        Tensor *k_rope = OpFactory::rope(g, k_reshape, inp_pos, rope_theta_table, "rope_k_" + std::to_string(i), interleaved_rope);

		// kvcache
		// 将k_rope 和 v_reshape 缓存起来，然后拼接一个完整的送入flase_attn
		auto result = g_ctx.acquire_kv_layer(i);
		if (!result){
			return std::unexpected(result.error());
		}
		KVLayerAccess& access = **result;
		ap.n_ctx = static_cast<uint32_t>(access.n_past); // 本层已缓存的历史 token 数
        ap.pages = access.pages.get();
        Tensor *k_cached = append_kv(g, k_rope, access, false);
        Tensor *v_cached = append_kv(g, v_reshape, access, true);

		// ----- Attention 使用本轮 Q 和完整 KV ------
		// 传统全量走 flash_attn，启用 Quest 分页 KV 走 flash_attn_quest
		cur = ap.pages
			? OpFactory::flash_attn_quest(g, q_rope, k_cached, v_cached, ap, "flash_attn_quest_" + std::to_string(i))
			: OpFactory::flash_attn(g, q_rope, k_cached, v_cached, ap, "flash_attn_" + std::to_string(i));

		// reshape，因为flash_attn自动处理了permute了，所以整个qwen3无需permute算子，只要reshape即可
		cur = OpFactory::reshape(g, cur, {n_embd_head_v * n_head, n_tokens, 1, 1}, "attn_reshape_" + std::to_string(i));

		// Wo
		cur = OpFactory::mul_mat(g, _weights.layers[i].wo, cur, "o_proj" + std::to_string(i));

		// linear
		Tensor *ffn_inp = OpFactory::add(g, cur, inpSA, "ffn_inp_" + std::to_string(i));

		// feed-forward network ffn下一阶段

		// rms_norm
		cur = OpFactory::rms_norm(g, ffn_inp, _weights.layers[i].ffn_norm, _hparams.rms_norm_eps, "ffn_norm_" + std::to_string(i));

		// 两路并行投影
		Tensor *ffn_gate = OpFactory::mul_mat(g, _weights.layers[i].ffn_gate, cur, "ffn_gate_" + std::to_string(i));
		Tensor *ffn_up = OpFactory::mul_mat(g, _weights.layers[i].ffn_up, cur, "ffn_up_" + std::to_string(i));

		// silu
		Tensor *ffn_gate_silu = OpFactory::silu(g, ffn_gate,"ffn_gate_silu_"+std::to_string(i));

		// mul
		Tensor *ffn_inter = OpFactory::mul(g, ffn_up, ffn_gate_silu,"ffn_inter_"+std::to_string(i));

		// mul_mat
		Tensor *ffn_out = OpFactory::mul_mat(g, _weights.layers[i].ffn_down, ffn_inter, "ffn_out_"+std::to_string(i));

		// linear
		cur = OpFactory::add(g, ffn_out, ffn_inp,"result_out_"+std::to_string(i));

		//把cur赋给下一层接着输入
		inpL=cur;
	}

	// n_layer结束之后
	
	//rms_norm
	Tensor *final_norm = OpFactory::rms_norm(g, inpL, _weights.output_norm, _hparams.rms_norm_eps, "result_norm");
	
	Tensor *logits = OpFactory::mul_mat(g, _weights.output, final_norm,"logits");

	// 标记输出
	g.mark_output(logits);

	return g;
}