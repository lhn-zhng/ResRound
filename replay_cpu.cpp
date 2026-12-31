// Qwen3-4B step-zero replay, portable CPU path. No Torch extension or CUDA runtime.
// Reproduce a fixed virtual launch; distribute work over host threads independently.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

namespace {
static_assert(sizeof(float)==4 && sizeof(double)==8 && std::numeric_limits<float>::is_iec559
              && std::numeric_limits<double>::is_iec559, "IEEE 754 required");
constexpr unsigned lanes = 188u * 1536u;
struct Four { uint32_t a,b,c,d; };

inline Four draw(uint32_t seed, uint32_t index, uint32_t batch) {
    // Philox4x32-10. The subsequence is the virtual thread, not the host thread.
    Four v{batch,0,index,0};
    uint32_t j=0;
    for (int i=0;i<10;i++) {
        uint64_t p=uint64_t(v.a)*0xd2511f53u;
        uint64_t q=uint64_t(v.c)*0xcd9e8d57u;
        v={uint32_t(q>>32)^v.b^seed,uint32_t(q),uint32_t(p>>32)^v.d^j,uint32_t(p)};
        seed+=0x9e3779b9u;
        j+=0xbb67ae85u;
    }
    return v;
}

inline uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}
inline uint16_t bf16(float f) {
    auto b=bits(f);
    return uint16_t((b+0x7fffu+((b>>16)&1u))>>16);
}

// Fixed evaluation order for Linux x86_64 and macOS arm64. Avoid host-specific
// logf / sincosf implementations. All inputs to log are normal and positive.
inline float fixed_log(float f) {
    auto b=bits(f);
    int e=int(b>>23)-127;
    double m=1.+(b&0x7fffffu)*0x1p-23;
    if(m>1.4142135623730951) {m*=.5; ++e;}
    double x=(m-1.)/(m+1.);
    double t=x*x, p=1./17;
    for(int k=15; k>=1; k-=2) p=1./k+t*p;
    return float(2.*x*p+e*0.69314718055994530942);
}
inline void pair_bf(uint32_t a, uint32_t b, float scale, uint16_t& s, uint16_t& c) {
    constexpr float tau=0x1.921fb6p+2f;
    float u=float((double(float(a))+.5)*0x1p-32);
    float v=float((double(float(b))+.5)*(double(tau)*0x1p-32));
    float mag=std::sqrt(-2.f*fixed_log(u));
    constexpr double halfpi=1.57079632679489661923;
    int q=int(double(v)/halfpi+.5);
    double x=(double(v)*double(0.31830988618379067f)*2.-q)*halfpi, t=x*x;
    float sn=float(x*(1.+t*(-1./6+t*(1./120+t*(-1./5040+t*(1./362880+t*(-1./39916800+t/6227020800.)))))));
    float cs=float(1.+t*(-1./2+t*(1./24+t*(-1./720+t*(1./40320+t*(-1./3628800+t/479001600.))))));
    if(q&1) std::swap(sn,cs);
    if(q&2) sn=-sn;
    if((q+1)&2) cs=-cs;
    s=bf16((mag*sn)*scale+0.f);
    c=bf16((mag*cs)*scale+0.f);
}
} // namespace

// Fill a contiguous local TP slice beginning on a virtual launch boundary.
// 'batch' is measured in groups of four draws. Each call advances the
// original counter by ceil(n / (4*lanes)), including a partially used tail.
extern "C" int fill_shard(uint16_t *out, uint32_t n, uint32_t seed, uint32_t batch,
                          float scale, uint32_t threads) {
    if(!threads || threads>128 || !out || n>200000000) return -1;
    auto worker=[=](unsigned ith){
        for(unsigned group=0;group*4*lanes<n;group++) {
            const unsigned start=group*4*lanes;
            const unsigned end=std::min(lanes,n-start);
            for(unsigned i=end*ith/threads;i<end*(ith+1)/threads;i++) {
                const auto v=draw(seed,i,batch+group);
                uint16_t a,b,c,d;
                pair_bf(v.a,v.b,scale,a,b);
                pair_bf(v.c,v.d,scale,c,d);
                out[start+i]=a;
                if (start+i+lanes<n) out[start+i+lanes]=b;
                if (start+i+2*lanes<n) out[start+i+2*lanes]=c;
                if (start+i+3*lanes<n) out[start+i+3*lanes]=d;
            }
        }
    };
    std::vector<std::thread> jobs;
    try {
        for(unsigned i=1;i<threads;i++) jobs.emplace_back(worker,i);
    } catch (...) {
        for(auto& t:jobs) t.join();
        return -2;
    }
    worker(0);
    for(auto& t:jobs) t.join();
    return 0;
}
