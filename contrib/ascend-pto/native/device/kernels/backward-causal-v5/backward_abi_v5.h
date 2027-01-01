#pragma once
#include <cstdint>
struct PtoAttentionBackwardArgsV5 {
 uint32_t version,struct_bytes,batch,sequence,padded_sequence,storage_columns,query_rows,causal;
 uint64_t q,k,v,grad_output,saved_probability,grad_q,grad_k,grad_v,workspace,workspace_bytes;
};
static_assert(sizeof(PtoAttentionBackwardArgsV5)==112,"v4 fused ABI");
