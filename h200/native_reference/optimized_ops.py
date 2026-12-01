"""Retain verified dispatch optimizations; forbid sparse backward corrections."""
import torch
import sar_backward as sb
import optimized_v1 as core

def install():
    import backward_residual as br
    import direct_qii
    import unused_input
    core.install()
    br.quant=direct_qii.quant
    unused_input.install()
    def forbidden(*args,**kwargs):
        raise AssertionError('SAR sparse backward correction must be absent')
    sb.sparse_wgrad_inplace=forbidden
    from megatron.core.extensions.fp4_outlier.quantizer import OutlierAwareNVFP4QuantizerRef as Q
    previous=Q.quantize
    def capture(self,tensor,**kwargs):
        state=sb.ACTIVE.get()
        if (self.role=='linear_input' and state is not None and state['enabled']
            and state['candidate'] and state['g'] is None):
            assert 'x_raw' not in state
            x=tensor.detach().reshape(-1,tensor.shape[-1]).contiguous()
            assert x.dtype==torch.bfloat16
            state['x_raw']=x
            sb.COUNTS['raw_input_saved']+=1
        return previous(self,tensor,**kwargs)
    Q.quantize=capture
