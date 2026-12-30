// MicroMaxxer bounded read-only tensor operations; C ABI for future controllers.
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <vector>
#include <stdexcept>
#include <algorithm>
struct Reader { int fd; uint64_t size; size_t budget; std::atomic<bool> cancel{false}; ~Reader(){close(fd);} };
static void read_range(Reader& r,uint64_t off,void* dst,size_t n){
 if(off>r.size || n>r.size-off || n>r.budget)throw std::runtime_error("range/budget");
 size_t done=0;
 while(done<n){if(r.cancel.load())throw std::runtime_error("cancelled");
 auto k=pread(r.fd,static_cast<char*>(dst)+done,n-done,off+done);
 if(k<0 && errno==EINTR)continue;
 if(k<=0)throw std::runtime_error("read failed");
 done+=k;}
}
extern "C" {
void* mmx_reader_open(const char* path,size_t budget){
 if(!budget || budget>16*1024*1024)return nullptr;
 int fd=open(path,O_RDONLY|O_CLOEXEC);if(fd<0)return nullptr;
 struct stat st{};if(fstat(fd,&st)||!S_ISREG(st.st_mode)){close(fd);return nullptr;}
 try{return new Reader{fd,static_cast<uint64_t>(st.st_size),budget};}catch(...){close(fd);return nullptr;}
}
void mmx_reader_close(void* p){delete static_cast<Reader*>(p);}
void mmx_reader_cancel(void* p){static_cast<Reader*>(p)->cancel.store(true);}
int mmx_reader_read(void* p,uint64_t off,void* out,size_t n){try{read_range(*static_cast<Reader*>(p),off,out,n);return 0;}catch(...){return -1;}}
// Consumer callback must not retain the buffer. Cancellation checked between reads.
int mmx_reader_stream(void* p,uint64_t off,uint64_t n,int(*consume)(const void*,size_t,void*),void* user){
 auto& r=*static_cast<Reader*>(p);
 if(off>r.size || n>r.size-off || !consume)return -1;
 try{std::vector<uint8_t>b(std::min<uint64_t>(r.budget,n));
 while(n){size_t take=std::min<uint64_t>(b.size(),n);read_range(r,off,b.data(),take);if(consume(b.data(),take,user))return -2;
 (void)posix_fadvise(r.fd,off,take,POSIX_FADV_DONTNEED);off+=take;n-=take;}return 0;}catch(...){return -1;}
}
static float half(uint16_t h){int exp=(h>>10)&31;float v=exp==0?std::ldexp(float(h&1023),-24):exp==31?((h&1023)?NAN:INFINITY):std::ldexp(float(1024+(h&1023)),exp-25);return h&32768?-v:v;}
// F32 and Q4_0 scalar reference. Other formats deliberately use ggml adapter.
int mmx_decode(int type,const void* input,float* out,size_t n){
 if(type==0){std::memcpy(out,input,n*4);return 0;}
 if(type!=2 || n%32)return -1;
 auto* b=static_cast<const uint8_t*>(input);
 for(size_t i=0;i<n;i+=32,b+=18){uint16_t h;std::memcpy(&h,b,2);float d=half(h);for(int j=0;j<16;j++){out[i+j]=(int(b[2+j]&15)-8)*d;out[i+16+j]=(int(b[2+j]>>4)-8)*d;}}return 0;
}
// Row-by-row matvec. Workspace limited to encoded row + decoded row; x/y caller-owned.
int mmx_matvec(void* p,uint64_t off,int type,size_t cols,size_t rows,const float* x,float* y){
 auto& r=*static_cast<Reader*>(p);
 if(!cols || (type!=0&&type!=2) || (type==2&&cols%32) || cols>r.budget/8)return -1;
 size_t encoded=type==0?cols*4:cols/32*18;
 if(rows>(r.size-std::min(off,r.size))/encoded || off>r.size)return -1;
 try{std::vector<uint8_t>b(encoded);std::vector<float>v(cols);
 for(size_t j=0;j<rows;j++){read_range(r,off+j*encoded,b.data(),encoded);mmx_decode(type,b.data(),v.data(),cols);double sum=0;for(size_t i=0;i<cols;i++)sum+=double(v[i])*x[i];y[j]=float(sum);}return 0;}catch(...){return -1;}
}
}
