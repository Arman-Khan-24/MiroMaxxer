// v0.5 recurrent oracle symbol. The v0.4 independent double-precision oracle
// is already descriptor-driven, so it covers blocks 0/1/2 without engine code.
// This translation unit exposes the generalized symbol while oracle_v04.cpp
// keeps the original oracle_qwen35_block symbol for v0.4 tests.
extern "C" int oracle_qwen35_block(const void* params, const void* io);

extern "C" int oracle_qwen35_recurrent(const void* params, const void* io) {
    return oracle_qwen35_block(params, io);
}
