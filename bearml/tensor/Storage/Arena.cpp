#include "Arena.h"
#include <cassert>

namespace bearml {

    Arena::Arena(size_t bytes, const Device& device):
        buffer(std::make_shared<Storage>(bytes, device)), offset(0), allignment(device.is_cpu() ? 64 : 256){
        // nothing handed out yet - poison it all so stray reads trip ASAN
        if (device.is_cpu() && bytes > 0) ASAN_POISON_MEMORY_REGION(this->buffer->raw_data(), bytes);
    }

    std::shared_ptr<Storage> Arena::slice(size_t byte_offset, size_t nbytes) const {
        assert(byte_offset % this->allignment == 0 && "Arena::slice: planner offset not aligned");
        if (byte_offset > this->capacity() || nbytes > this->capacity() - byte_offset){ // subtraction form cannot overflow
            throw std::out_of_range("Arena (mempool): slice runs past the end of the buffer");
        }
        // no running total: the planner reuses slots, so slice(0,60) twice in a 100-byte arena is valid
        if (this->buffer->device().is_cpu()) ASAN_UNPOISON_MEMORY_REGION(static_cast<std::byte*>(this->buffer->raw_data()) + byte_offset, nbytes);
        return std::make_shared<Storage>(this->buffer, byte_offset, nbytes);
    }

    void* Arena::alloc_raw(size_t bytes){
        size_t real_bytes = ((bytes + this->allignment - 1) / this->allignment) * this->allignment; // pad to allignment
        if (real_bytes < bytes || real_bytes > this->capacity() - this->offset) throw std::bad_alloc(); // overflow or full
        void* p = static_cast<std::byte*>(this->buffer->raw_data()) + this->offset;
        if (this->buffer->device().is_cpu()) ASAN_UNPOISON_MEMORY_REGION(p, real_bytes); // shadow memory only covers host
        this->offset += real_bytes;
        return p;
    }

    template<typename T>
    std::span<T> Arena::alloc(size_t count){
        if (alignof(T) > this->allignment) throw std::invalid_argument("Arena::alloc: alignof(T) exceeds arena alignment");
        if (count > SIZE_MAX / sizeof(T)) throw std::bad_alloc(); // sizeof(T) * count would overflow
        T* p = static_cast<T*>(this->alloc_raw(sizeof(T) * count));
        return {p, count};
    }

    size_t Arena::used() const { return this->offset; }
    size_t Arena::remaining() const { return this->capacity() - this->offset; }
    size_t Arena::capacity() const { return this->buffer->number_of_bytes(); }

    void Arena::reset(){
        if (this->buffer->device().is_cpu()) ASAN_POISON_MEMORY_REGION(this->buffer->raw_data(), this->capacity()); // stale spans now trip ASAN
        this->offset = 0;
    }

    template std::span<float> Arena::alloc<float>(size_t);
    template std::span<double> Arena::alloc<double>(size_t);
    template std::span<int> Arena::alloc<int>(size_t);
    #if defined(__STDCPP_BFLOAT16_T__)
        template std::span<std::bfloat16_t> Arena::alloc<std::bfloat16_t>(size_t);
    #endif
}
