#pragma once
// 磁盘 mmap 槽位池（私有内部头文件，仅由 cudaCacheKVStorage.cpp 使用）
// 每个 DiskPool 管理一个匿名临时文件，并按页对齐的等长槽位对外分配/复用文件映射区域。
// TODO：目前的定位是“运行期临时扩展内存（把硬盘当冷 KV 的 Swap 空间）”，防止长程推理爆内存，同时也防止进程崩了在硬盘留一堆垃圾文件
#include <cerrno>
#include <climits>
#include <expected>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>
#include <sys/mman.h>
#include <unistd.h>
#include <fcntl.h>

namespace kv_backing {
    // 描述一个已映射到虚拟地址空间的磁盘槽位
    struct DiskSlot
    {
        void *address = nullptr; // mmap 返回的虚拟内存起始地址（可直接 memcpy / H2D 读取）
        size_t length = 0;       // 按系统页大小向上对齐后的映射长度（字节）
        size_t index = 0;        // 该槽位在共享临时文件中的下标（文件偏移 = index * length）
    };

    // 管理同一对象大小分组下的磁盘槽位：
    // - 首次申请时在指定目录创建临时文件并立即 unlink（进程退出或 close 后系统自动回收磁盘空间，不留垃圾文件）
    // - 释放槽位时仅解除 mmap 并将槽位下标放回 _free 复用，避免频繁扩缩文件
    class DiskPool{
        int _fd = -1;                 // 共享临时文件描述符；< 0 表示尚未创建
        size_t _slots = 0;            // 文件中已通过 posix_fallocate 预分配的总槽位数
        std::vector<size_t> _free;    // 已释放、可复用的空闲槽位下标栈

    public:
        ~DiskPool() { clear(); }

        // 申请一个至少容纳 bytes 字节的磁盘映射槽位（同一 DiskPool 要求每次传入相同的 bytes）
        std::expected<DiskSlot, std::error_code> take(const std::string &directory, size_t bytes){
            auto error = []
            { return std::unexpected(std::error_code(errno, std::generic_category())); };

            // 1. 懒创建共享临时文件：mkstemp 创建唯一文件后立刻 unlink，
            //    只要 _fd 未关闭文件数据仍有效，一旦 close 或进程异常崩溃，OS 会自动回收磁盘空间
            if (_fd < 0){
                auto path = (std::filesystem::path(directory) / "infer-kv-XXXXXX").string();
                _fd = mkstemp(path.data()); //把尾部 `XXXXXX` 替换成随机唯一字符串 + 原子地创建文件 + 以读写模式打开
                if (_fd < 0)
                    return error();
                // 删除目录项，即删除文件系统的文件名入口
                if (unlink(path.c_str()) != 0){
                    auto e = error();
                    clear();
                    return e;
                }
            }

            // 2. mmap 要求文件偏移量按 OS 内存页（通常 4 KiB）对齐，因此把槽位大小向上对齐到整页
            long alignment = sysconf(_SC_PAGESIZE); //sysconf 查询 _SC_PAGESIZE = 内存页大小
            if (alignment <= 0)
                return std::unexpected(std::make_error_code(std::errc::invalid_argument));
            size_t length = ((bytes + alignment - 1) / alignment) * alignment;  // 向上对齐

            // 3. 优先复用 _free 中的空闲槽位；没有空闲槽位时在文件末尾追加新槽位
            size_t index = _free.empty() ? _slots : _free.back();
            
            // 如果空闲槽为空就要开辟空间
            if (_free.empty()){
                // 防止 index * length 溢出 64 位有符号文件偏移量 off_t
                if (index >= size_t(INT64_MAX) / length)
                    return std::unexpected(std::make_error_code(std::errc::value_too_large));
                // 提前为 _free 预留容量，保证后续 release() 为 noexcept 不会因扩容抛异常
                _free.reserve(_slots + 1);
                // 预先在磁盘上真正落盘分配物理块，避免后续 memcpy 写映射区时因磁盘满触发 SIGBUS 崩溃
                int e = posix_fallocate(_fd, index * length, length);
                if (e)
                    return std::unexpected(std::error_code(e, std::generic_category()));
            }

            // 4. 将文件中 [index * length, (index + 1) * length) 映射到进程虚拟地址空间
            //    MAP_SHARED 保证写入会反映到底层文件，供后续 msync / madvise(MADV_DONTNEED) 落盘并释放页缓存
            void *data = mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_SHARED, _fd, index * length);
            if (data == MAP_FAILED)
                return error();

            // 5. 映射成功后才正式提交槽位状态变更
            if (_free.empty())
                ++_slots;
            else
                _free.pop_back();
            return DiskSlot{data, length, index};
        }

        // 归还一个磁盘槽位：解除虚拟地址映射，保留磁盘空间并将下标放回 _free 复用
        void release(DiskSlot slot) noexcept{
            munmap(slot.address, slot.length);
            _free.push_back(slot.index);
        }

        // 关闭临时文件并重置池状态（调用前需保证所有已借出的 DiskSlot 都已 release）
        void clear() noexcept{
            if (_fd >= 0)
                close(_fd);
            _fd = -1;
            _slots = 0;
            _free.clear();
        }
    };
}
