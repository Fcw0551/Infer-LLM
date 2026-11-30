#include <cstring>
#include "../include/op_factory.hpp"

// OpFactory :: function

// 不需要想batch，batch由上层去构建即可

// 唯一创建中间张量的地方,生命周期交给graph，graph析构时释放
Tensor *OpFactory::create_tensor(Graph &g, std::string_view name, DataType type, std::initializer_list<int64_t> shape){
    auto t = make_unique<Tensor>(name, type, shape);
    return g.add_node(std::move(t));
}

// 基础算子
//TODO：暂时没有支持广播的机制
Tensor *OpFactory::add(Graph &g, Tensor *a, Tensor *b, std::string_view name){
    // 维度肯定要ab一致
    assert(a->dims[0] == b->dims[0]);
    assert(a->dims[1] == b->dims[1]);
    assert(a->dims[2] == b->dims[2]);
    assert(a->dims[3] == b->dims[3]);
    assert(a->dataType == b->dataType);

    Tensor *result = create_tensor(g, name, a->dataType, {a->dims[0], a->dims[1], a->dims[2], a->dims[3]});
    result->op = OperationType::GGML_OP_ADD;
    result->tensorRole = TensorRole::TENSOR_ROLE_ACTIVATION;
    result->src[0] = a;
    result->src[1] = b;
    return result;
}
Tensor *OpFactory::sub(Graph &g, Tensor *a, Tensor *b, std::string_view name){
    // 维度肯定要ab一致
    assert(a->dims[0] == b->dims[0]);
    assert(a->dims[1] == b->dims[1]);
    assert(a->dims[2] == b->dims[2]);
    assert(a->dims[3] == b->dims[3]);
    assert(a->dataType == b->dataType);

    Tensor *result = create_tensor(g, name, a->dataType, {a->dims[0], a->dims[1], a->dims[2], a->dims[3]});
    result->op = OperationType::GGML_OP_SUB;
    result->tensorRole = TensorRole::TENSOR_ROLE_ACTIVATION;
    result->src[0] = a;
    result->src[1] = b;
    return result;
}
Tensor *OpFactory::mul(Graph &g, Tensor *a, Tensor *b, std::string_view name){
    // 维度肯定要ab一致
    assert(a->dims[0] == b->dims[0]);
    assert(a->dims[1] == b->dims[1]);
    assert(a->dims[2] == b->dims[2]);
    assert(a->dims[3] == b->dims[3]);
    assert(a->dataType == b->dataType);

    Tensor *result = create_tensor(g, name, a->dataType, {a->dims[0], a->dims[1], a->dims[2], a->dims[3]});
    result->op = OperationType::GGML_OP_MUL;
    result->tensorRole = TensorRole::TENSOR_ROLE_ACTIVATION;
    result->src[0] = a;
    result->src[1] = b;
    return result;
}
Tensor *OpFactory::div(Graph &g, Tensor *a, Tensor *b, std::string_view name){
    // 维度肯定要ab一致
    assert(a->dims[0] == b->dims[0]);
    assert(a->dims[1] == b->dims[1]);
    assert(a->dims[2] == b->dims[2]);
    assert(a->dims[3] == b->dims[3]);
    assert(a->dataType == b->dataType);

    Tensor *result = create_tensor(g, name, a->dataType, {a->dims[0], a->dims[1], a->dims[2], a->dims[3]});
    result->op = OperationType::GGML_OP_DIV;
    result->tensorRole = TensorRole::TENSOR_ROLE_ACTIVATION;
    result->src[0] = a;
    result->src[1] = b;
    return result;
}

// embedding查询
Tensor *OpFactory::embedding(Graph &g,Tensor *token_embd,Tensor *input_token){

    // token_embd  : [n_embd , n_vocab]
    // input_token : [n_tokens]
    // embedding   : [n_embd , n_tokens]
    uint64_t n_embd = token_embd->dims[0];
    uint64_t n_tokens = input_token->dims[0];

    // src0 ： 表  
    // src1 ： 索引
    Tensor *result = create_tensor(g, "embedding", token_embd->dataType, {n_embd, n_tokens});
    result->op = OperationType::GGML_OP_GET_ROWS;
    result->tensorRole = TensorRole::TENSOR_ROLE_ACTIVATION;
    result->src[0] = token_embd;
    result->src[1] = input_token;
    return result;
}

// 矩阵乘
// w: [n_embd, n_out], x: [n_embd, n_tokens] → out: [n_out, n_tokens]
Tensor *OpFactory::mul_mat(Graph &g, Tensor *w, Tensor *x, std::string_view name){
    uint64_t n_out = w->dims[1];
    uint64_t n_tokens = x->dims[1];
    Tensor *result = create_tensor(g, name, x->dataType, {n_out, n_tokens});
    result->op = OperationType::GGML_OP_MUL_MAT;
    result->tensorRole = TensorRole::TENSOR_ROLE_ACTIVATION;
    result->src[0] = w;
    result->src[1] = x;
    return result;
}

// 归一化 : 求平方和 开根号 乘以gamma
Tensor *OpFactory::rms_norm(Graph &g, Tensor *x, Tensor *weight, float eps, std::string_view name){
    // x     :[n_embd , n_tokens]
    // weight:[n_embd,1,1,1]
    // rms_norm_i : [n_embd , n_tokens]
    Tensor *result = create_tensor(g, name, x->dataType, {x->dims[0], x->dims[1], x->dims[2], x->dims[3]});
    result->op = OperationType::GGML_OP_RMS_NORM;
    result->tensorRole = TensorRole::TENSOR_ROLE_ACTIVATION;
    result->src[0] = x;
    result->src[1] = weight;
    std::memcpy(&result->op_params[0], &eps, sizeof(eps));
    return result;
}

//Tensor *OpFactory::layer_norm(Graph &g, Tensor *x, Tensor *weight, Tensor *bias, float eps);

// 激活
Tensor *OpFactory::silu(Graph &g, Tensor *x, std::string_view name){
    Tensor *result = create_tensor(g, name, x->dataType, {x->dims[0], x->dims[1], x->dims[2], x->dims[3]});
    result->op = OperationType::GGML_OP_UNARY;
    result->tensorRole = TensorRole::TENSOR_ROLE_ACTIVATION;
    result->src[0] = x;
    uint32_t sub = static_cast<uint32_t>(OperationType_unary_op::GGML_UNARY_OP_SILU);
    std::memcpy(&result->op_params[0], &sub, 4);
    return result;
}
//Tensor *OpFactory::gelu(Graph &g, Tensor *x);

// 位置编码
Tensor *OpFactory::rope(Graph &g, Tensor *x, Tensor *inp_pos, Tensor *rope_theta_table, std::string_view name, bool interleaved){
    // 输入和输出形状一致
    Tensor *result = create_tensor(g, name, x->dataType, {x->dims[0], x->dims[1], x->dims[2], x->dims[3]});
    result->op = OperationType::GGML_OP_ROPE;
    result->op_params[0] = interleaved;
    result->tensorRole = TensorRole::TENSOR_ROLE_ACTIVATION;
    result->src[0] = x;
    result->src[1] = inp_pos;
    result->src[2] = rope_theta_table;
    return result;
}

// 注意力
//Tensor *OpFactory::soft_max(Graph &g, Tensor *x, Tensor *mask, float scale);
Tensor *OpFactory::flash_attn(Graph &g, Tensor *q, Tensor *k, Tensor *v, const AttnParams &p, std::string_view name){
    // q[n_embd,n_tokens]
    // k[n_embd,n_tokens]
    // v[n_embd,n_tokens]
    Tensor *result = create_tensor(g, name, q->dataType, {v->dims[0], q->dims[1],q->dims[2], q->dims[3]});
    result->op = OperationType::GGML_OP_FLASH_ATTN_EXT;
    result->tensorRole = TensorRole::TENSOR_ROLE_ACTIVATION;
    result->src[0] = q;
    result->src[1] = k;
    result->src[2] = v;
    static_assert(sizeof(p) <= sizeof(result->op_params));
    std::memcpy(&result->op_params[0], &p, sizeof(p));
    return result;
}

Tensor *OpFactory::flash_attn_quest(Graph &g, Tensor *q, Tensor *k, Tensor *v, const AttnParams &p, std::string_view name){
    Tensor *result = create_tensor(g, name, q->dataType, {v->dims[0], q->dims[1], q->dims[2], q->dims[3]});
    result->op = OperationType::GGML_OP_FLASH_ATTN_QUEST;
    result->tensorRole = TensorRole::TENSOR_ROLE_ACTIVATION;
    result->src[0] = q;
    result->src[1] = k;
    result->src[2] = v;
    static_assert(sizeof(p) <= sizeof(result->op_params));
    std::memcpy(&result->op_params[0], &p, sizeof(p));
    return result;
}

// 索引
// table: [n_embd, n_vocab], indices: [n_tokens] → out: [n_embd, n_tokens]
//Tensor *OpFactory::get_rows(Graph &g, Tensor *table, Tensor *indices);

// 形状 TODO当前 CPU 实现会复制数据到独立输出，并不是共享存储的 view
Tensor* OpFactory::reshape(Graph& g, Tensor* x,std::initializer_list<int64_t> shape, std::string_view name) {
    // 校验元素总数一致
    int64_t new_total = 1;
    for (int64_t d : shape) new_total *= d;
    assert(static_cast<uint64_t>(new_total) == x->element_count());

    // 创建新张量
    Tensor* result = create_tensor(g, name, x->dataType, shape);
    result->op     = OperationType::GGML_OP_RESHAPE;
    result->tensorRole = TensorRole::TENSOR_ROLE_ACTIVATION;
    result->src[0] = x;
    return result;
}
//Tensor *OpFactory::permute(Graph &g, Tensor *x, std::initializer_list<int> axes);
//Tensor *OpFactory::cont(Graph &g, Tensor *x); // 强制连续
//Tensor *OpFactory::view(Graph &g, Tensor *x, std::initializer_list<int64_t> shape);
