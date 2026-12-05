#ifndef __DAV_CUBE__
template<bool SUM, int DEST>
AICORE inline void Reduce1024Specialized(){
 using M=Tile<TileType::Vec,float,16,1024,BLayout::RowMajor,16,1024>;
 using C=Tile<TileType::Vec,float,16,1,BLayout::ColMajor,16,1>;
 M x,tmp;C dst;TASSIGN(x,0);TASSIGN(tmp,65536);TASSIGN(dst,DEST);
 using Op=typename std::conditional<SUM,pto::TRowSumOp<float>,pto::TRowMaxOp<float>>::type;
 Op::GroupReduceInstrImpl(tmp.data(),x.data(),128,1,1,8);
 Op::GroupReduceInstrImpl(tmp.data()+1024,x.data()+8192,128,1,1,8);
 pipe_barrier(PIPE_V);
 Op::GroupReduceInstrImpl(tmp.data(),tmp.data(),32,1,1,8);
 pipe_barrier(PIPE_V);
 Op::BinInstrImpl(tmp.data(),tmp.data(),tmp.data()+8,2,8,16,16,1,2,2);
 pipe_barrier(PIPE_V);
 Op::GroupReduceInstrImpl(dst.data(),tmp.data(),2,1,1,8);
 pipe_barrier(PIPE_V);
}
template<int W>
AICORE inline void OnlineTail(__gm__ float* scores,__gm__ bfloat16_t* probs,
 __gm__ float* m,__gm__ float* l,__gm__ float* alpha,
 __gm__ uint8_t* triangle,bool first,bool diagonal,bool preloaded,__gm__ float* next_scores){
 using M=Tile<TileType::Vec,float,16,W,BLayout::RowMajor,16,W>;
 using F=Tile<TileType::Vec,float,1,16*W,BLayout::RowMajor,1,16*W>;
 using BF=Tile<TileType::Vec,bfloat16_t,1,16*W,BLayout::RowMajor,1,16*W>;
 using BM=Tile<TileType::Vec,bfloat16_t,16,W,BLayout::RowMajor,16,W>;
 using R=Tile<TileType::Vec,float,1,16,BLayout::RowMajor,1,16>;
 using C=Tile<TileType::Vec,float,16,1,BLayout::ColMajor,16,1>;
 using G=GlobalTensor<float,Shape<1,1,1,16,W>,Stride<16384,16384,16384,1024,1>>;
 using GR=GlobalTensor<float,Shape<1,1,1,1,16>,Stride<64,64,64,16,1>>;
 using GB=GlobalTensor<bfloat16_t,Shape<1,1,1,16,W>,Stride<16384,16384,16384,1024,1>>;
 using MK=Tile<TileType::Vec,uint8_t,16,W/8,BLayout::RowMajor,16,W/8>;
 using MT=Tile<TileType::Vec,uint8_t,1,32,BLayout::RowMajor,1,32>;
 using GMK=GlobalTensor<uint8_t,Shape<1,1,1,16,W/8>,Stride<2048,2048,2048,128,1>>;
 using RT=Tile<TileType::Vec,float,16,W/2,BLayout::RowMajor,16,W/2>;RT tmp;
 MK mask;MT st;M x,p;R mr,lr,nr,ar,sr,work;C nc,sc;F pf;BF bf;BM bm;
 TASSIGN(x,0);TASSIGN(mask,65536);TASSIGN(st,165376);TASSIGN(p,0);TASSIGN(tmp,65536);
 TASSIGN(mr,163840);TASSIGN(lr,164096);TASSIGN(nr,164352);TASSIGN(ar,164608);TASSIGN(sr,164864);TASSIGN(work,165120);TASSIGN(bf,65536); // Reuse dead reduction scratch after TROWSUM completion.
 G gx(scores);GR gm(m),gl(l),ga(alpha);GB gp(probs);
 if(preloaded)wait_flag(PIPE_MTE3,PIPE_MTE2,EVENT_ID1);
 if(!preloaded)TLOAD(x,gx);if(diagonal){GMK gt(triangle);TLOAD(mask,gt);}
 if(!first){TLOAD(mr,gm);TLOAD(lr,gl);}
 set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
 if(first){TEXPANDS(mr,-1.e30f);TEXPANDS(lr,0.f);}
 TMULS(x,x,0.08838834764831845f);pipe_barrier(PIPE_V);
 if(diagonal){TSELS(x,mask,x,st,-1.e30f);pipe_barrier(PIPE_V);}
 TRESHAPE(nc,nr);if constexpr(W==1024){Reduce1024Specialized<false,164352>();}else{TROWMAX(nc,x,tmp);}pipe_barrier(PIPE_V);
 TMAX(nr,nr,mr);pipe_barrier(PIPE_V);
 TSUB(ar,mr,nr);pipe_barrier(PIPE_V);TEXP(ar,ar);pipe_barrier(PIPE_V);
 vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(188416),reinterpret_cast<__ubuf__ uint32_t*>(nr.data()),1,8,2);
 pipe_barrier(PIPE_V);
 pto::TRowExpandBinaryCountMode<pto::RowExpandSubOp<float>,float,8,W,W>(p.data(),x.data(),reinterpret_cast<__ubuf__ float*>(188416),16,W);pipe_barrier(PIPE_V);TEXP(p,p);pipe_barrier(PIPE_V);
 TRESHAPE(sc,sr);if constexpr(W==1024){Reduce1024Specialized<true,164864>();}else{TROWSUM(sc,p,tmp);}pipe_barrier(PIPE_V);
 TMUL(work,lr,ar);pipe_barrier(PIPE_V);TADD(lr,work,sr);pipe_barrier(PIPE_V);
 TRESHAPE(pf,p);TCVT(bf,pf,RoundMode::CAST_RINT);TRESHAPE(bm,bf);
 set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
 if(next_scores){set_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);G gn(next_scores);TLOAD(x,gn);} // x is dead after conversion; next helper MTE2->V completes the prefetch.
 TSTORE(gp,bm);TSTORE(gm,nr);TSTORE(gl,lr);TSTORE(ga,ar);if(next_scores){set_flag(PIPE_MTE3,PIPE_MTE2,EVENT_ID1);}else{pipe_barrier(PIPE_ALL);}
}
AICORE inline void OnlineCausal(__gm__ float* scores,__gm__ bfloat16_t* probs,
 __gm__ float* m,__gm__ float* l,__gm__ float* alpha,__gm__ uint8_t* triangle,
 bool first,bool diagonal,bool preloaded,__gm__ float* next_scores,uint32_t width){
 if(width==256)OnlineTail<256>(scores,probs,m,l,alpha,triangle,first,diagonal,preloaded,next_scores);
 else if(width==512)OnlineTail<512>(scores,probs,m,l,alpha,triangle,first,diagonal,preloaded,next_scores);
 else if(width==768)OnlineTail<768>(scores,probs,m,l,alpha,triangle,first,diagonal,preloaded,next_scores);
 else OnlineTail<1024>(scores,probs,m,l,alpha,triangle,first,diagonal,preloaded,next_scores);
}

template<int PART>
AICORE inline void UpdateAccResident(__gm__ float* pv,__gm__ float* acc,__gm__ float* alpha,
 __gm__ float* l,__gm__ float* m,__gm__ bfloat16_t* out,
 __gm__ float* saved_m,__gm__ float* saved_l,bool first,bool last){
 using M=Tile<TileType::Vec,float,64,128,BLayout::RowMajor,64,128>;
 using R=Tile<TileType::Vec,float,1,64,BLayout::RowMajor,1,64>;
 using C=Tile<TileType::Vec,float,64,1,BLayout::ColMajor,64,1>;
 using F=Tile<TileType::Vec,float,1,8192,BLayout::RowMajor,1,8192>;
 using BF=Tile<TileType::Vec,bfloat16_t,1,8192,BLayout::RowMajor,1,8192>;
 using BM=Tile<TileType::Vec,bfloat16_t,64,128,BLayout::RowMajor,64,128>;
 using G=GlobalTensor<float,Shape<1,1,1,64,128>,Stride<8192,8192,8192,128,1>>;
 using GR=GlobalTensor<float,Shape<1,1,1,1,64>,Stride<64,64,64,64,1>>;
 using GB=GlobalTensor<bfloat16_t,Shape<1,1,1,64,128>,Stride<8192,8192,8192,128,1>>;
 M x,y;R ar,lr,mr;C ac,lc;F yf;BF bf;BM bm;
 TASSIGN(x,0);TASSIGN(y,98304+PART*32768);TASSIGN(ar,65536);TASSIGN(lr,65792);TASSIGN(mr,66048);TASSIGN(bf,66304);
 G gx(pv),gy(acc);GR ga(alpha),gl(l),gm(m),gsm(saved_m),gsl(saved_l);GB go(out);
 TLOAD(x,gx);TLOAD(ar,ga);if(last){TLOAD(lr,gl);TLOAD(mr,gm);}
 set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
 if(first){TEXPANDS(y,0.f);pipe_barrier(PIPE_V);}
 TRESHAPE(ac,ar);TROWEXPANDMUL(y,y,ac);pipe_barrier(PIPE_V);TADD(y,y,x);pipe_barrier(PIPE_V);
 if(last){TRESHAPE(lc,lr);TROWEXPANDDIV(y,y,lc);pipe_barrier(PIPE_V);TRESHAPE(yf,y);TCVT(bf,yf,RoundMode::CAST_RINT);TRESHAPE(bm,bf);}
 set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
 if(last){TSTORE(go,bm);TSTORE(gsm,mr);TSTORE(gsl,lr);}
 pipe_barrier(PIPE_ALL);
}

#endif
#ifdef __DAV_CUBE__
using CachedQ256=Tile<TileType::Mat,bfloat16_t,256,128,BLayout::ColMajor,256,128,SLayout::RowMajor,512>;
using CachedK512=Tile<TileType::Mat,bfloat16_t,128,512,BLayout::RowMajor,128,512,SLayout::ColMajor,512>;
using CachedV1024=Tile<TileType::Mat,bfloat16_t,1024,128,BLayout::ColMajor,1024,128,SLayout::RowMajor,512>;
AICORE inline void LoadQ256(__gm__ bfloat16_t* q){
 using G=GlobalTensor<bfloat16_t,Shape<1,1,1,256,128>,Stride<32768,32768,32768,128,1>>;
 CachedQ256 qm;TASSIGN(qm,65536);G g(q);TLOAD(qm,g);pipe_barrier(PIPE_ALL);
}
AICORE inline void LoadV1024(__gm__ bfloat16_t* v){
 using G=GlobalTensor<bfloat16_t,Shape<1,1,1,1024,128>,Stride<131072,131072,131072,128,1>>;
 CachedV1024 vm;TASSIGN(vm,262144);G g(v);TLOAD(vm,g);
}
template<int W>
AICORE inline void LoadVTail(__gm__ bfloat16_t* v){
 using G=GlobalTensor<bfloat16_t,Shape<1,1,1,W,128>,Stride<W*128,W*128,W*128,128,1>>;
 using V=Tile<TileType::Mat,bfloat16_t,1024,128,BLayout::ColMajor,W,128,SLayout::RowMajor,512>;
 V vm;TASSIGN(vm,262144);G g(v);TLOAD(vm,g);
}
AICORE inline void LoadVBounded(__gm__ bfloat16_t* v,uint32_t width){
 if(width==256)LoadVTail<256>(v);else if(width==512)LoadVTail<512>(v);else if(width==768)LoadVTail<768>(v);else LoadV1024(v);
}
AICORE inline void QkQ256K1024(__gm__ float* o,__gm__ bfloat16_t* k,__gm__ bfloat16_t* current_v,uint32_t keyBlocks){
 using KG=GlobalTensor<bfloat16_t,Shape<1,1,1,128,512>,Stride<65536,65536,65536,1,128>,Layout::DN>;
 using OG=GlobalTensor<float,Shape<1,1,1,128,128>,Stride<131072,131072,131072,1024,1>>;
 CachedQ256 qm;CachedK512 km;TASSIGN(qm,65536);TASSIGN(km,131072);
 TileLeft<bfloat16_t,128,128,128,128> left[2];TileRight<bfloat16_t,128,128,128,128> right[2];
 TileAcc<float,128,128,128,128> acc[2];
 TASSIGN(left[0],0);TASSIGN(left[1],32768);TASSIGN(right[0],0);TASSIGN(right[1],32768);TASSIGN(acc[0],0);TASSIGN(acc[1],65536);

 TEXTRACT(left[0],qm,0,0);TEXTRACT(left[1],qm,128,0);
 set_flag(PIPE_M,PIPE_MTE1,EVENT_ID0);set_flag(PIPE_M,PIPE_MTE1,EVENT_ID1);
 for(int kp=0;kp<keyBlocks;++kp){
  if(kp%4==0){
   if(kp==4)wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID1);
   if(keyBlocks-kp==2){
    using GK=GlobalTensor<bfloat16_t,Shape<1,1,1,128,256>,Stride<32768,32768,32768,1,128>,Layout::DN>;
    using KT=Tile<TileType::Mat,bfloat16_t,128,512,BLayout::RowMajor,128,256,SLayout::ColMajor,512>;
    KT kt;TASSIGN(kt,131072);GK g(k+(kp/4)*65536);TLOAD(kt,g);
   }else{KG g(k+(kp/4)*65536);TLOAD(km,g);}
   set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID0);
   if(current_v && kp==(keyBlocks<=4?0:4))LoadV1024(current_v);
  }
  event_t ks=static_cast<event_t>(kp&1);wait_flag(PIPE_M,PIPE_MTE1,ks);
  TEXTRACT(right[kp&1],km,0,(kp%4)*128);
  if(kp==3 && keyBlocks>4)set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID1);
  set_flag(PIPE_MTE1,PIPE_M,ks);wait_flag(PIPE_MTE1,PIPE_M,ks);
  for(int qp=0;qp<2;++qp){
   event_t qs=static_cast<event_t>(qp);
   if(kp>0)wait_flag(PIPE_FIX,PIPE_M,qs);
   TMATMUL(acc[qp],left[qp],right[kp&1]);
   set_flag(PIPE_M,PIPE_FIX,qs);wait_flag(PIPE_M,PIPE_FIX,qs);
   OG out(o+qp*131072+kp*128);TSTORE(out,acc[qp]);set_flag(PIPE_FIX,PIPE_M,qs);
  }
  // Both query users have consumed this K operand before its next overwrite.
  set_flag(PIPE_M,PIPE_MTE1,ks);
 }
 wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID0);wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID1);
 wait_flag(PIPE_FIX,PIPE_M,EVENT_ID0);wait_flag(PIPE_FIX,PIPE_M,EVENT_ID1);pipe_barrier(PIPE_ALL);
}
#endif
#ifdef __DAV_CUBE__
template<int QROWS>
AICORE inline void ForwardPvK128(__gm__ float *output,
    __gm__ bfloat16_t *probability, __gm__ bfloat16_t *value,
    uint64_t keyBlocks, uint32_t columns)
{
    constexpr int M = QROWS, D = 128, N = 128;
    constexpr int MAX_K = 2048;
    using QGlobal = GlobalTensor<bfloat16_t, Shape<1,1,1,M,D>,
        Stride<-1,-1,-1,-1,1>>;
    using KGlobal = GlobalTensor<bfloat16_t, Shape<1,1,1,D,N>,
        Stride<D*N,D*N,D*N,N,1>>;
    using OGlobal = GlobalTensor<float, Shape<1,1,1,M,N>,
        Stride<M*N,M*N,M*N,N,1>>;
    using QMat = Tile<TileType::Mat,bfloat16_t,M,D,
        BLayout::ColMajor,M,D,SLayout::RowMajor,512>;
    using KMat = Tile<TileType::Mat,bfloat16_t,D,N,
        BLayout::ColMajor,D,N,SLayout::RowMajor,512>;

    QMat qm[2];
    CachedV1024 vm;TASSIGN(vm,262144);
    TileLeft<bfloat16_t,M,D,M,D> left[2];
    TileRight<bfloat16_t,D,N,D,N> right[2];
    TileAcc<float,M,N,M,N> accum;

    // QROWS128: L1 P at0/32KiB, V at64/96KiB.
    // L0A and L0B each have two32KiB operand slots.
    TASSIGN(qm[0],0);
    TASSIGN(qm[1],QROWS*128*2);

    TASSIGN(left[0],0);
    TASSIGN(left[1],QROWS*128*2);
    TASSIGN(right[0],0);
    TASSIGN(right[1],32768);
    TASSIGN(accum,0);

    set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID0);
    set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID1);
    set_flag(PIPE_M,PIPE_MTE1,EVENT_ID0);
    set_flag(PIPE_M,PIPE_MTE1,EVENT_ID1);
    for (uint64_t keyBlock = 0; keyBlock < keyBlocks; ++keyBlock) {
        const event_t slot = static_cast<event_t>(keyBlock & 1);
        QGlobal q(probability + keyBlock * D, {}, {M*columns,M*columns,M*columns,columns,1});
        KGlobal k(value + keyBlock * D * N);

        wait_flag(PIPE_MTE1,PIPE_MTE2,slot);
        TLOAD(qm[slot],q);
        set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID0);


        wait_flag(PIPE_M,PIPE_MTE1,slot);
        wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID0);
        TEXTRACT(left[slot],qm[slot],0,0);
        TEXTRACT(right[slot],vm,keyBlock*128,0);
        set_flag(PIPE_MTE1,PIPE_MTE2,slot);

        set_flag(PIPE_MTE1,PIPE_M,slot);
        wait_flag(PIPE_MTE1,PIPE_M,slot);
        if (keyBlock == 0) {
            TMATMUL(accum,left[slot],right[slot]);
        } else {
            TMATMUL_ACC(accum,accum,left[slot],right[slot]);
        }
        set_flag(PIPE_M,PIPE_MTE1,slot);
    }
    wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID0);
    wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID1);
    wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID0);
    wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID1);
    set_flag(PIPE_M,PIPE_FIX,EVENT_ID0);
    wait_flag(PIPE_M,PIPE_FIX,EVENT_ID0);
    OGlobal o(output);
    TSTORE(o,accum);
    pipe_barrier(PIPE_ALL);
}
#endif
// EXPERIMENTAL one-block QK lookahead; original wide256 mathematics unchanged.
// Adds one128x256FP32 score buffer per active Cube/Vector group (128KiB).
// No new publication or transaction semantics; raw kernel must be qualified.

constexpr uint64_t PREFETCH_SLOT_BYTES=2756608;
__global__ AICORE void ForwardCausalTailKernel(__gm__ uint64_t* ffts,__gm__ bfloat16_t* q,
 __gm__ bfloat16_t* k,__gm__ bfloat16_t* v,__gm__ bfloat16_t* out,
 __gm__ float* saved_m,__gm__ float* saved_l,__gm__ uint8_t* triangle,
 __gm__ uint8_t* workspace,uint32_t n,uint32_t h,uint32_t kvh,uint32_t logical){
 set_atomic_none();set_mask_norm();
#ifdef __DAV_CUBE__
 set_l1_3d_size(0);set_padding(0);
#else
 set_vector_mask(uint64_t(-1),uint64_t(-1));
#endif
 set_ffts_base_addr(reinterpret_cast<uint64_t>(ffts));
 for(uint64_t ordinal=get_block_idx();ordinal<logical;ordinal+=get_block_num()){
  uint64_t group=ordinal/20,lane=ordinal%20;
  uint64_t rank=((group&1) && group<logical/20)?group*20+19-lane:ordinal;
  uint64_t nb=n/256, heads=logical/nb;
  uint64_t work=(rank%heads)*nb+(nb-1-rank/heads); // Bijective batch/head and descending-query mapping.
  uint64_t qb=work%(n/256),head=(work/(n/256))%h,batch=work/(n/256*h),kv=head/(h/kvh);
  auto* base=workspace+get_block_idx()*PREFETCH_SLOT_BYTES;
  auto* score=reinterpret_cast<__gm__ float*>(base);
  auto* p=reinterpret_cast<__gm__ bfloat16_t*>(base+1048576);
  auto* pv=reinterpret_cast<__gm__ float*>(base+1572864);
  auto* acc=reinterpret_cast<__gm__ float*>(base+1572864); // Unused GM accumulator argument.
  auto* m=reinterpret_cast<__gm__ float*>(base+1703936);auto* l=m+256;auto* alpha=l+256;
  uint64_t row=(batch*h+head)*n+qb*256,kvrow=(batch*kvh+kv)*n;
#ifdef __DAV_CUBE__
  LoadQ256(q+row*128);
#endif
  for(uint32_t kb=0;kb<=qb/4;++kb){
   score=reinterpret_cast<__gm__ float*>(base+((kb&1)?1708032:0));
#ifdef __DAV_CUBE__
   // Current score is already complete after the preceding iteration's prefetch.
   if(kb==0)QkQ256K1024(score,k+kvrow*128,nullptr,qb<4?2*(qb%4+1):8);
   ffts_cross_core_sync(PIPE_FIX,0x21|(0<<8));
   // Independent score buffer: overlap the next QK with current vector softmax.
   // Qwen3QkWide256 ends with PIPE_ALL, so prefetched GM writes finish before
   // the next iteration signals readiness. P/PV/stats remain disjoint.
   if(kb<qb/4){
    auto* next_score=reinterpret_cast<__gm__ float*>(base+(((kb+1)&1)?1708032:0));
    QkQ256K1024(next_score,k+(kvrow+(kb+1)*1024)*128,v+(kvrow+kb*1024)*128,kb+1==qb/4?2*(qb%4+1):8);
    if(kb&1)ffts_cross_core_sync(PIPE_FIX,0x21|(6<<8));
    else ffts_cross_core_sync(PIPE_FIX,0x21|(5<<8));
   }
   if(kb==qb/4){LoadVBounded(v+(kvrow+kb*1024)*128,256*(qb%4+1));pipe_barrier(PIPE_ALL);} // Final macro has no next QK to hide V transfer.
   wait_flag_dev(1);
   ForwardPvK128<128>(pv,p,v+(kvrow+kb*1024)*128,kb==qb/4?2*(qb%4+1):8,1024);
   ffts_cross_core_sync(PIPE_FIX,0x21|(2<<8));
   wait_flag_dev(3);
   ForwardPvK128<128>(pv+16384,p+131072,v+(kvrow+kb*1024)*128,kb==qb/4?2*(qb%4+1):8,1024);
   ffts_cross_core_sync(PIPE_FIX,0x21|(4<<8));
#else
   uint32_t off=get_subblockid()*64;
   wait_flag_dev(0);
   for(uint32_t qp=(kb==0?0:1);qp<2;++qp){
    for(uint32_t qi=0;qi<4;++qi){uint32_t r=off+qp*128+qi*16;
     OnlineCausal(score+r*1024,p+r*1024,m+r,l+r,alpha+r,triangle+(qb%4)*32768+r*128,kb==0,kb==qb/4,qi>0,qi<3?score+(r+16)*1024:nullptr,kb==qb/4?256*(qb%4+1):1024);
    }
    if(qp==0)ffts_cross_core_sync(PIPE_MTE3,0x21|(1<<8));
    else ffts_cross_core_sync(PIPE_MTE3,0x21|(3<<8));
   }
   wait_flag_dev(2);
   UpdateAccResident<0>(pv+off*128,acc+off*128,alpha+off,l+off,m+off,out+(row+off)*128,saved_m+row+off,saved_l+row+off,kb==0,kb==qb/4);
   if(kb<qb/4){
    if(kb&1)wait_flag_dev(6);else wait_flag_dev(5);
    auto* next_score=reinterpret_cast<__gm__ float*>(base+(((kb+1)&1)?1708032:0));
    for(uint32_t qi=0;qi<4;++qi){uint32_t r=off+qi*16;
     OnlineCausal(next_score+r*1024,p+r*1024,m+r,l+r,alpha+r,triangle+(qb%4)*32768+r*128,false,kb+1==qb/4,qi>0,qi<3?next_score+(r+16)*1024:nullptr,kb+1==qb/4?256*(qb%4+1):1024);
    }
    ffts_cross_core_sync(PIPE_MTE3,0x21|(1<<8));
   }
   wait_flag_dev(4);
   UpdateAccResident<1>(pv+(off+128)*128,acc+(off+128)*128,alpha+off+128,l+off+128,m+off+128,out+(row+off+128)*128,saved_m+row+off+128,saved_l+row+off+128,kb==0,kb==qb/4);
   // Each next P half follows its own prior Update; P1 also gates score reuse.
#endif
  }
  pipe_barrier(PIPE_ALL);
 }
}
extern "C" int streaming_forward256_prefetch(void* stream,void* q,void* k,void* v,void* out,void* m,void* l,void* triangle,void* workspace,uint64_t bytes,uint32_t b,uint32_t h,uint32_t kv,uint32_t n){
 if((b!=1&&b!=2&&b!=4)||!(((h==16||h==32||h==40||h==64)&&kv==8)||(h==12&&kv==2&&n<=2048))||!n||n%256||n>8192)return -78512; // Exact experiment; triangle must be8x128x128 packed uint8.
 if(!stream||!q||!k||!v||!out||!m||!l||!triangle||!workspace)return -78001;
 if(!b||b>4||!kv||h%kv||!n||n%256||n>8192)return -78002;
 uint32_t group=h/kv;if(group!=2&&group!=4&&group!=5&&group!=8&&group!=6)return -78003;
 uint32_t logical=b*h*(n/256),blocks=logical<20?logical:20;if(bytes<blocks*PREFETCH_SLOT_BYTES)return -78004;
 uint64_t addr=0;uint32_t len=0;auto st=rtGetC2cCtrlAddr(&addr,&len);if(st)return st;if(!addr||!len)return -78005;
 ForwardCausalTailKernel<<<blocks,nullptr,stream>>>((uint64_t*)addr,(bfloat16_t*)q,(bfloat16_t*)k,(bfloat16_t*)v,(bfloat16_t*)out,(float*)m,(float*)l,(uint8_t*)triangle,(uint8_t*)workspace,n,h,kv,logical);
 return int(rtPeekAtLastError(RT_THREAD_LEVEL));
}

extern "C" uint64_t streaming_forward256_prefetch_workspace(uint32_t b,uint32_t h,uint32_t n){
 uint32_t logical=b*h*(n/256),blocks=logical<20?logical:20;return blocks*PREFETCH_SLOT_BYTES;
}
