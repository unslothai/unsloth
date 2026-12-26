#pragma once
#include <cstdint>
struct PtoAttentionForwardArgsV5 {
 uint32_t version,struct_bytes,batch,sequence,padded_sequence,storage_columns,query_rows,causal;
 uint64_t q,k,v,mask,output,saved_probability,workspace,workspace_bytes;
};
static_assert(sizeof(PtoAttentionForwardArgsV5)==96,"v4 causal ABI");
