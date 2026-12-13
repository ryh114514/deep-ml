def classify_llm_phases(num_params: int, sequence_length: int, batch_size: int, bytes_per_param: int, peak_flops: float, peak_bandwidth: float) -> dict:
    """
    Analyze prefill and decode phases of LLM inference using the Roofline Model.

    Args:
        num_params: Total number of model parameters
        sequence_length: Number of input tokens processed during prefill
        batch_size: Number of sequences processed in parallel during decode
        bytes_per_param: Memory footprint per parameter (e.g., 2 for FP16)
        peak_flops: Hardware peak compute throughput (FLOP/s)
        peak_bandwidth: Hardware peak memory bandwidth (bytes/s)

    Returns:
        Dictionary containing ridge_point and analysis dicts for 'prefill' and 'decode',
        each with total_flops, memory_bytes, arithmetic_intensity, bottleneck,
        achieved_flops, and utilization_percent.
    """
    ans={}
    ans['ridge_point']=round(peak_flops/peak_bandwidth,4)
    ans['prefill']={}
    ans['prefill']['total_flops']=num_params*sequence_length*2
    ans["prefill"]['memory_bytes']=num_params*bytes_per_param
    ans['prefill']['arithmetic_intensity']=round(ans['prefill']['total_flops']/ans["prefill"]['memory_bytes'],4)
    ans['prefill']['bottleneck']= 'compute-bound' if (ans['prefill']['arithmetic_intensity']>=ans['ridge_point']) else 'memory-bound'
    ans['prefill']['achieved_flops']=round(min(peak_flops,peak_bandwidth*ans['prefill']['arithmetic_intensity']),4)
    ans['prefill']['utilization_percent']=round(ans['prefill']['achieved_flops']/peak_flops*100,4)
    ans['decode']={}
    ans['decode']['total_flops']=num_params*batch_size*2
    ans["decode"]['memory_bytes']=num_params*bytes_per_param
    ans['decode']['arithmetic_intensity']=round(ans['decode']['total_flops']/ans["decode"]['memory_bytes'],4)
    ans['decode']['bottleneck']=  'compute-bound' if (ans['decode']['arithmetic_intensity']>=ans['ridge_point']) else 'memory-bound'
    ans['decode']['achieved_flops']=round(min(peak_flops,peak_bandwidth*ans['decode']['arithmetic_intensity']),4)
    ans['decode']['utilization_percent']=round(ans['decode']['achieved_flops']/peak_flops*100,4)
    return ans