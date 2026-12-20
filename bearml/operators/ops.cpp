#include "ops.h"

std::string to_string(const OpAttributes& attr) {
    constexpr std::string_view attr_print = "Attributes: dim={}, pad_mode={}, pad_amount={}, constant={}, constant_on_left = {} \n";
    return std::format(attr_print, attr.dim, pad_mode_name(attr.pad_mode), attr.pad_amount, attr.constant, attr.constant_on_left);
}

std::string_view pad_mode_name(Padding_Op_Code mode) {
    switch (mode) {
        case Padding_Op_Code::PAD_CONSTANT: return "PAD_CONSTANT";
    }
    return "PAD_UNKNOWN";
}
