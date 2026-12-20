#include "ir.h"
#include "operators/ops.h"
#include <format>
#include <stdexcept>
#include <string>

namespace bearml {

    // one line of IR text for a node - use dtype_name() for the element type
    std::string to_string(const IRNode& n) {

        // IRNodeType node_type = IRNodeType::OP;        // leaf or op
        // OP_Code op = OP_Code::NO_OP;                  // NO_OP for leaves
        // std::vector<std::shared_ptr<IRNode>> inputs;  // the edges of the graph - empty for leaves
        // std::vector<int> shape;                       // logical dims only - layout (strides) is decided when materializing
        // DType dtype;                                  // element type, known at build time
        // Device device;                                // where it will be computed
        // OpAttributes op_attrs;                        // op parameters (dim, scalar constant, ...)
        // std::shared_ptr<AnyTensor> leaf_value;        // real data - PARAMETER/CONSTANT only, keeps its own strides
        // int id = -1;
        if (n.id == -1) throw std::runtime_error("node not initialized");
        std::string fmt = "{} = {} : {}";
        std::string op_fmt = "{}({})";
        std::string output;

        switch (n.op){
            case OP_Code::NO_OP: {
                //
                break;
            }
            default: {
                if (n.node_type == IRNodeType::OP){
                    std::string params = "";
                    for (int i =0 ;i <n.inputs.size(); i++){
                        params+= "%"+std::to_string(n.inputs[i]->id) + (i!=n.inputs.size()-1 ? "," : "");
                    }
                    std::string op=std::format(op_fmt,std::to_string(n.op) , params);
                    output=std::format(fmt, "%"+std::to_string(n.id),op,to_string(n.op_attrs)  );
                } else {
                    // we have leaf
                }
            }
        }

        return "";
    }
}
