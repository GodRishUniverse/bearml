#pragma once
#include <version>                                     // defines the feature-test macros below

// enum value to its name via C++26 static reflection (GCC 16+ with -std=c++26 -freflection)
// guarded by feature-test macros, so older compilers and nvcc (C++17) see BEARML_HAS_ENUM_REFLECTION 0 and nothing else
#if defined(__cpp_lib_reflection) && defined(__cpp_expansion_statements)
    #define BEARML_HAS_ENUM_REFLECTION 1

    #include <meta>
    #include <string_view>
    #include <type_traits>

    namespace bearml {
        // returns a view of a static, null-terminated name - never dangles
        template <typename E> requires std::is_enum_v<E>
        constexpr std::string_view enum_name(E value) {
            template for (constexpr auto e : std::define_static_array(std::meta::enumerators_of(^^E))) {
                if (value == [:e:]) return std::meta::identifier_of(e);
            }
            return "<unknown>";
        }
    }
#else
    #define BEARML_HAS_ENUM_REFLECTION 0
#endif
