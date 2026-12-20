#pragma once
#include "Storage.h"
#include "devices/device_type.h"
#include <memory>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <stdexcept>
#include <cstdint>
#include <stdfloat>

#if __has_include(<sanitizer/asan_interface.h>)
    #include <sanitizer/asan_interface.h> // no-op macros unless built with -fsanitize=address
#else
    #define ASAN_POISON_MEMORY_REGION(addr, size) ((void)(addr), (void)(size))
    #define ASAN_UNPOISON_MEMORY_REGION(addr, size) ((void)(addr), (void)(size))
#endif

namespace bearml {

    // arena allocators do one big alloc's -> refer to https://github.com/GodRishUniverse/aralloc
    class Arena {
        private:
            std::shared_ptr<bearml::Storage> buffer; // one big allocation
            // free-space tracking belongs in the memory planner (plan_memory), not here
            size_t offset; // bump position - used by alloc/create only, slice() ignores it
            size_t allignment; // 256 on CUDA, 64 on CPU

            void* alloc_raw(size_t bytes); // bump: rounds bytes up to allignment, throws std::bad_alloc when full
        public:
            Arena(size_t bytes, const bearml::Device& device);

            Arena(const Arena&) = delete; // non-copyable: two copies would hand out the same bytes
            Arena& operator=(const Arena&) = delete;
            Arena(Arena&&) = delete; // non-movable: outstanding spans point into this arena
            Arena& operator=(Arena&&) = delete;

            // planner-chosen region as a view Storage - its parent pointer keeps the buffer alive
            std::shared_ptr<bearml::Storage> slice(size_t byte_offset, size_t nbytes) const;

            // count uninitialized T's - non-owning view, invalid after reset() or once the arena dies
            template<typename T>
            std::span<T> alloc(size_t count = 1);

            // constructs one T in place (CPU only) - destructor is never run, so T must be trivially destructible
            template<typename T, typename... Args>
            T& create(Args&&... args);

            size_t used() const;
            size_t remaining() const;
            size_t capacity() const;

            void reset(); // frees everything at once - every span/reference handed out is now dangling
    };

    // in the header (not Arena.cpp) since Args is open-ended and cannot be explicitly instantiated
    template<typename T, typename... Args>
    T& Arena::create(Args&&... args){
        static_assert(std::is_trivially_destructible_v<T>, "Arena::create: reset() never runs destructors");
        if (!this->buffer->device().is_cpu()) throw std::logic_error("Arena::create: placement new needs host memory");
        if (alignof(T) > this->allignment) throw std::invalid_argument("Arena::create: alignof(T) exceeds arena alignment");
        T* p = static_cast<T*>(this->alloc_raw(sizeof(T)));
        return *new (p) T(std::forward<Args>(args)...);
    }

}
