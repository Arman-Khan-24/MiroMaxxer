// Native fixed-target Qwen3.5 2B block 3. No ggml execution dependency.
#include "mmx_attention_v05.h"
#include "mmx_engine.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <vector>

namespace {
using namespace mmx;
constexpr uint64_t H = 2048, D = 256, KV = 512, F = 6144;
struct Spec { uint64_t cols, rows; int type; };
constexpr Spec specs[] = {
    {H,1,0}, {H,4096,2}, {H,KV,2}, {H,KV,2}, {D,1,0}, {D,1,0},
    {H,H,2}, {H,1,0}, {H,F,2}, {H,F,2}, {F,H,2}
};
// Widths are per token; scores/probabilities allocated only when requested.
#define ACTIVATIONS(X) \
 X(attn_norm,H) X(q_gate,4096) X(q,H) X(gate,H) X(k,KV) X(v,KV) \
 X(q_norm,H) X(k_norm,KV) X(q_rope,H) X(k_rope,KV) \
 X(attn_context,H) X(gate_sigmoid,H) X(attn_gated,H) X(attn_out,H) \
 X(residual1,H) X(post_norm,H) X(ffn_gate,F) X(ffn_up,F) X(ffn_act,F) \
 X(ffn_down,H) X(block_out,H)

struct Range { uintptr_t begin, end; };
bool range(const void* p, uint64_t bytes, Range& r) {
    r.begin = reinterpret_cast<uintptr_t>(p);
    if (!p || r.begin % alignof(float) || bytes > UINTPTR_MAX-r.begin) return false;
    r.end = r.begin + bytes;
    return true;
}
int validate(const mmx_qwen35_attention_params& p,
             const mmx_qwen35_attention_inputs& in,
             const mmx_qwen35_attention_outputs& out,
             const mmx_qwen35_attention_trace* tr) {
    if (!p.path || !*p.path || p.block_index != 3 || !p.n_positions ||
        p.n_positions > kMaxPositions || !p.tile_size ||
        p.workers < 1 || p.workers > 2 || p.buffer_count < 1 || p.buffer_count > 2 ||
        p.rms_eps != 1.0e-6f || p.rope_freq_base != 10000000.0f || p.rope_dimensions != 64 ||
        !p.cache_capacity || p.cache_capacity > 262144 || p.past_length > p.cache_capacity ||
        p.n_positions > p.cache_capacity-p.past_length ||
        (p.cancel_flag && reinterpret_cast<uintptr_t>(p.cancel_flag)%alignof(int32_t))) return MMX_E_INVALID;
    for (int i=0; i<MMX_Q35_ATTN_TENSOR_COUNT; ++i) {
        const auto& d=p.tensors[i]; const auto& s=specs[i];
        if (d.type != s.type) return (d.type==0 || d.type==2 || d.type==3) ? MMX_E_INVALID : MMX_E_UNSUPPORTED;
        const uint64_t block_bytes = s.type==2 ? 18 : s.type==3 ? 20 : 0;
        const uint64_t bytes = s.type==0 ? s.cols*s.rows*4 : (s.cols/32)*block_bytes*s.rows;
        if (d.ne0!=s.cols || d.ne1!=s.rows || d.bytes!=bytes || d.reserved ||
            d.file_offset>uint64_t(INT64_MAX)-bytes) return MMX_E_INVALID;
    }
    Range r{};
    if (!range(in.x,p.n_positions*H*4,r) ||
        (p.past_length && (!range(in.k_cache,p.past_length*KV*4,r) ||
                           !range(in.v_cache,p.past_length*KV*4,r)))) return MMX_E_INVALID;
    // Disallow overlapping writable destinations: no ambiguous commit order.
    Range dest[27]{}; size_t count=0;
    auto add = [&](const void* ptr,uint64_t bytes) {
        Range a{}; if (!range(ptr,bytes,a)) return false;
        for (size_t j=0;j<count;++j) if (a.begin<dest[j].end && dest[j].begin<a.end) return false;
        dest[count++]=a; return true;
    };
    if (!add(out.block_out,p.n_positions*H*4) || !add(out.k_cache,p.cache_capacity*KV*4) ||
        !add(out.v_cache,p.cache_capacity*KV*4) ||
        !out.length_out || reinterpret_cast<uintptr_t>(out.length_out)%alignof(uint64_t) ||
        !add(out.length_out,sizeof(uint64_t))) return MMX_E_INVALID;
    if (tr) {
#define CHECK(name,width) if (tr->name && !(tr->name==out.block_out && &tr->name==&tr->block_out) && !add(tr->name,p.n_positions*(width)*4)) return MMX_E_INVALID;
        ACTIVATIONS(CHECK)
#undef CHECK
        const uint64_t n=p.n_positions*8*(p.past_length+p.n_positions)*4;
        if ((tr->scores && !add(tr->scores,n)) || (tr->probabilities && !add(tr->probabilities,n))) return MMX_E_INVALID;
    }
    return MMX_OK;
}
void norm(const float* x,const float* w,float* y,uint64_t n,float eps) {
    double ss=0; for(uint64_t i=0;i<n;++i) ss+=double(x[i]*x[i]);
    const float scale=1.0f/std::sqrt(float(ss/double(n))+eps);
    for(uint64_t i=0;i<n;++i) y[i]=(x[i]*scale)*w[i];
}
void rope(const float* x,float* y,uint64_t heads,uint64_t pos) {
    std::memcpy(y,x,heads*D*4);
    // Equal text t/h/w positions: the MRoPE section choice has no effect.
    const float step=std::pow(10000000.0f,-2.0f/64.0f);
    for(uint64_t h=0;h<heads;++h) {
        float theta=float(pos);
        for(uint64_t j=0;j<32;++j) {
            const float c=std::cos(theta),s=std::sin(theta);
            const float a=x[h*D+j],b=x[h*D+j+32];
            y[h*D+j]=a*c-b*s; y[h*D+j+32]=a*s+b*c;
            theta*=step;
        }
    }
}

int run(const mmx_qwen35_attention_params& p,const mmx_qwen35_attention_inputs& in,
        const mmx_qwen35_attention_outputs& out,const mmx_qwen35_attention_trace* tr,
        MemoryBudget& budget,mmx_qwen35_block_stats& st) {
    int rc=validate(p,in,out,tr); if(rc) return rc;
    if(cancel_requested(p.cancel_flag)) return MMX_E_CANCELLED;
    const uint64_t P=p.n_positions,N=p.past_length+P;
    st.n_positions=p.n_positions; st.tile_size=p.tile_size;
    st.workers=p.workers; st.buffer_count=p.buffer_count;
    st.caller_owned_input_bytes=P*H*4; st.caller_owned_output_bytes=P*H*4;
    st.caller_owned_initial_state_bytes=p.past_length*KV*8;
    st.caller_owned_final_state_bytes=p.cache_capacity*KV*8+sizeof(uint64_t);
    uint64_t act_count=0;
#define COUNT(name,width) act_count+=P*(width); if(tr && tr->name) st.caller_owned_trace_bytes+=P*(width)*4;
    ACTIVATIONS(COUNT)
#undef COUNT
    const uint64_t score_count=P*8*N;
    if(tr && tr->scores) {act_count+=score_count;st.caller_owned_trace_bytes+=score_count*4;}
    if(tr && tr->probabilities) {act_count+=score_count;st.caller_owned_trace_bytes+=score_count*4;}
    act_count+=N; // one reused head's softmax scratch, not a quadratic default allocation
    BudgetHold ah,ch,kh,ph;
    if((rc=ah.acquire(&budget,kActivations,act_count*4))) return rc;
    if((rc=ch.acquire(&budget,kCache,4608*4))) return rc;
    if((rc=kh.acquire(&budget,kAttentionKv,N*KV*8))) return rc;
    // std::string may allocate: reserve its storage before construction.
    if((rc=ph.acquire(&budget,kSchedulerMetadata,std::strlen(p.path)+1))) return rc;
    std::string path(p.path);
    std::vector<float> act(act_count),small(4608),state(N*KV*2);
    st.runtime_owned_activation_bytes=act_count*4;
    st.runtime_owned_state_bytes=N*KV*8;
    st.runtime_owned_small_weight_cache_bytes=4608*4;
    mmx_qwen35_attention_trace a{}; uint64_t cursor=0;
#define TAKE(name,width) a.name=act.data()+cursor;cursor+=P*(width);
    ACTIVATIONS(TAKE)
#undef TAKE
    if(tr && tr->scores) {a.scores=act.data()+cursor;cursor+=score_count;}
    if(tr && tr->probabilities) {a.probabilities=act.data()+cursor;cursor+=score_count;}
    float* scratch=act.data()+cursor;
    float* keys=state.data();float* values=keys+N*KV;
    if(p.past_length) {
        std::memcpy(keys,in.k_cache,p.past_length*KV*4);
        std::memcpy(values,in.v_cache,p.past_length*KV*4);
    }
    auto matrix=[&](int id,const float* x,float* y) {
        const auto& d=p.tensors[id];
        mmx_stream_batch_params mp{};
        mp.type=d.type;mp.cols=d.ne0;mp.rows=d.ne1;mp.x=x;mp.y=y;
        mp.n_positions=p.n_positions;mp.range_length=d.bytes;mp.tile_size=p.tile_size;
        mp.buffer_count=p.buffer_count;mp.workers=p.workers;mp.cancel_flag=p.cancel_flag;
        mmx_exec_stats es{};++st.matvec_calls;
        const int result=run_stream_matvec_batch(path,d.file_offset,d.bytes,mp,budget,&es);
        if(result==MMX_OK) st.stream_calls+=p.workers;
        st.tiles+=es.tiles;st.weight_bytes_read+=es.bytes_read;st.matrix_bytes_read+=es.bytes_read;
        st.rows_processed+=es.rows_processed;st.io_ns+=es.io_ns;st.io_wait_ns+=es.io_wait_ns;
        st.compute_ns+=es.compute_ns;st.backpressure_ns+=es.backpressure_wait_ns;
        st.staging_slots_peak=std::max(st.staging_slots_peak,uint64_t(es.staging_slots_peak_sum));
        st.staging_bytes_peak=std::max(st.staging_bytes_peak,es.staging_bytes_peak_sum);
        return result;
    };
    auto load=[&](int id,float* dst) {
        const auto& d=p.tensors[id];int err=0;
        StreamRange r{0,d.bytes,std::min(p.tile_size,d.bytes),p.buffer_count};
        auto stream=TileStream::open(path,d.file_offset,d.bytes,r,budget,&err,p.cancel_flag);
        if(!stream) return err?err:MMX_E_IO;
        ++st.stream_calls;uint64_t copied=0;int result=MMX_OK;
        for(;;) {
            if(cancel_requested(p.cancel_flag)) {result=MMX_E_CANCELLED;break;}
            TileView v{};int nr=stream->next(&v);if(nr==1) break;
            if(nr<0) {result=nr;break;}
            if(!v.size || v.size>d.bytes-copied) {
                stream->release(v.token);result=MMX_E_SHORT;break;
            }
            std::memcpy(reinterpret_cast<uint8_t*>(dst)+copied,v.data,v.size);copied+=v.size;
            result=stream->release(v.token);if(result) break;
        }
        if(!result && copied!=d.bytes) result=MMX_E_SHORT;
        if(result) stream->cancel();
        const auto ss=stream->stats();const int close_rc=stream->close();
        st.tiles+=ss.tiles_consumed;st.weight_bytes_read+=ss.bytes_consumed;
        st.small_weight_bytes_read+=ss.bytes_consumed;st.io_ns+=ss.io_ns;st.io_wait_ns+=ss.io_wait_ns;
        st.backpressure_ns+=ss.backpressure_wait_ns;
        st.staging_slots_peak=std::max(st.staging_slots_peak,uint64_t(ss.max_occupied_slots));
        st.staging_bytes_peak=std::max(st.staging_bytes_peak,ss.max_occupied_bytes);
        return result?result:(close_rc?close_rc:ss.error);
    };
    uint64_t t=now_ns();
    rc=load(MMX_Q35_A_NORM,small.data());
    if(!rc) rc=load(MMX_Q35_A_POST_NORM,small.data()+H);
    if(!rc) rc=load(MMX_Q35_A_Q_NORM,small.data()+2*H);
    if(!rc) rc=load(MMX_Q35_A_K_NORM,small.data()+2*H+D);
    if(!rc) for(uint64_t i=0;i<P;++i) norm(in.x+i*H,small.data(),a.attn_norm+i*H,H,p.rms_eps);
    st.phase_ns[0]=now_ns()-t;if(rc) return rc;
    t=now_ns();
    rc=matrix(MMX_Q35_A_Q,a.attn_norm,a.q_gate);
    if(!rc) rc=matrix(MMX_Q35_A_K,a.attn_norm,a.k);
    if(!rc) rc=matrix(MMX_Q35_A_V,a.attn_norm,a.v);
    st.phase_ns[1]=now_ns()-t;if(rc) return rc;
    t=now_ns();
    for(uint64_t i=0;i<P;++i) {
        for(uint64_t h=0;h<8;++h) {
            std::memcpy(a.q+i*H+h*D,a.q_gate+i*4096+h*512,D*4);
            std::memcpy(a.gate+i*H+h*D,a.q_gate+i*4096+h*512+D,D*4);
            norm(a.q+i*H+h*D,small.data()+2*H,a.q_norm+i*H+h*D,D,p.rms_eps);
        }
        for(uint64_t h=0;h<2;++h) norm(a.k+i*KV+h*D,small.data()+2*H+D,a.k_norm+i*KV+h*D,D,p.rms_eps);
        rope(a.q_norm+i*H,a.q_rope+i*H,8,p.past_length+i);
        rope(a.k_norm+i*KV,a.k_rope+i*KV,2,p.past_length+i);
        std::memcpy(keys+(p.past_length+i)*KV,a.k_rope+i*KV,KV*4);
        std::memcpy(values+(p.past_length+i)*KV,a.v+i*KV,KV*4);
    }
    st.phase_ns[2]=now_ns()-t;
    t=now_ns();
    for(uint64_t i=0;i<P;++i) for(uint64_t h=0;h<8;++h) {
        if(cancel_requested(p.cancel_flag)) return MMX_E_CANCELLED;
        const uint64_t valid=p.past_length+i+1,kh=h/4,base=(i*8+h)*N;
        float maximum=-std::numeric_limits<float>::infinity();
        for(uint64_t j=0;j<valid;++j) {
            if((j&255)==0 && cancel_requested(p.cancel_flag)) return MMX_E_CANCELLED;
            double dot=0;for(uint64_t d=0;d<D;++d) dot+=double(a.q_rope[i*H+h*D+d])*keys[j*KV+kh*D+d];
            scratch[j]=float(dot)*0.0625f;maximum=std::max(maximum,scratch[j]);
        }
        if(a.scores) {
            std::memcpy(a.scores+base,scratch,valid*4);
            std::fill(a.scores+base+valid,a.scores+base+N,-std::numeric_limits<float>::infinity());
        }
        double denominator=0;
        for(uint64_t j=0;j<valid;++j) {scratch[j]=std::exp(scratch[j]-maximum);denominator+=scratch[j];}
        const float inv=1.0f/float(denominator);
        for(uint64_t j=0;j<valid;++j) scratch[j]*=inv;
        if(a.probabilities) {
            std::memcpy(a.probabilities+base,scratch,valid*4);
            std::fill(a.probabilities+base+valid,a.probabilities+base+N,0.0f);
        }
        for(uint64_t d=0;d<D;++d) {
            double acc=0;for(uint64_t j=0;j<valid;++j) acc+=double(scratch[j])*values[j*KV+kh*D+d];
            const uint64_t index=i*H+h*D+d;
            a.attn_context[index]=float(acc);
            a.gate_sigmoid[index]=1.0f/(1.0f+std::exp(-a.gate[index]));
            a.attn_gated[index]=a.attn_context[index]*a.gate_sigmoid[index];
        }
    }
    st.phase_ns[3]=now_ns()-t;
    t=now_ns();rc=matrix(MMX_Q35_A_OUTPUT,a.attn_gated,a.attn_out);
    st.phase_ns[4]=now_ns()-t;if(rc) return rc;
    t=now_ns();
    for(uint64_t i=0;i<P*H;++i) a.residual1[i]=in.x[i]+a.attn_out[i];
    for(uint64_t i=0;i<P;++i) norm(a.residual1+i*H,small.data()+H,a.post_norm+i*H,H,p.rms_eps);
    st.phase_ns[5]=now_ns()-t;
    t=now_ns();rc=matrix(MMX_Q35_A_FFN_GATE,a.post_norm,a.ffn_gate);
    if(!rc) rc=matrix(MMX_Q35_A_FFN_UP,a.post_norm,a.ffn_up);
    if(!rc) for(uint64_t i=0;i<P*F;++i) a.ffn_act[i]=(a.ffn_gate[i]/(1.0f+std::exp(-a.ffn_gate[i])))*a.ffn_up[i];
    st.phase_ns[6]=now_ns()-t;if(rc) return rc;
    t=now_ns();rc=matrix(MMX_Q35_A_FFN_DOWN,a.ffn_act,a.ffn_down);
    if(!rc) for(uint64_t i=0;i<P*H;++i) a.block_out[i]=a.residual1[i]+a.ffn_down[i];
    st.phase_ns[7]=now_ns()-t;if(rc) return rc;
    if(cancel_requested(p.cancel_flag)) return MMX_E_CANCELLED;
    // Commit has no fallible operations. Input aliases are now safe.
    std::memcpy(out.block_out,a.block_out,P*H*4);
    std::memcpy(out.k_cache,keys,N*KV*4);std::memcpy(out.v_cache,values,N*KV*4);
    if(tr) {
#define COPY(name,width) if(tr->name) std::memcpy(tr->name,a.name,P*(width)*4);
        ACTIVATIONS(COPY)
#undef COPY
        if(tr->scores) std::memcpy(tr->scores,a.scores,score_count*4);
        if(tr->probabilities) std::memcpy(tr->probabilities,a.probabilities,score_count*4);
    }
    *out.length_out=N;
    return MMX_OK;
}
#undef ACTIVATIONS
} // namespace

extern "C" int mmx_qwen35_attention_run(const mmx_qwen35_attention_params* p,
    const mmx_qwen35_attention_inputs* in,const mmx_qwen35_attention_outputs* out,
    const mmx_qwen35_attention_trace* trace,void* budget,mmx_qwen35_block_stats* stats) {
    mmx_qwen35_block_stats st{};
    const uint64_t start=mmx::now_ns();
    int rc=MMX_E_INVALID;
    auto* b=static_cast<mmx::MemoryBudget*>(budget);
    uint64_t rejected=0;
    if(b) rejected=b->stats_v04().rejected_reservations;
    try {
        if(p && in && out && b) rc=run(*p,*in,*out,trace,*b,st);
    } catch(const std::bad_alloc&) {rc=MMX_E_BUDGET;}
      catch(...) {rc=MMX_E_INVALID;}
    st.wall_ns=mmx::now_ns()-start;st.error=rc;
    if(b) {const auto bs=b->stats_v04();st.runtime_total_peak_bytes=bs.total_peak;st.runtime_budget_rejected=bs.rejected_reservations-rejected;}
    if(stats) *stats=st;
    return rc;
}
