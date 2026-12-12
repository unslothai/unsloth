#pragma once
#include <cstdint>
struct PtoDecodeArgsV3 {
 uint32_t version,struct_bytes,batch,key_length,padded_key_length,storage_columns,query_rows;
 uint64_t q,k,v,mask,output,probability_scratch,workspace,workspace_bytes;
};
static_assert(sizeof(PtoDecodeArgsV3)==96,"v2 ABI");
