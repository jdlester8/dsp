## Benchmark
1. benchmark_all.py

## Results

| Symbols | Modulation | CPU (MSym/s) | GPU (MSym/s) | Speedup |
| ---: | --- | ---: | ---: | ---: |
| 1,024 | QPSK | 145.85 | 2.14 | 0.01x |
| 1,024 | 16-QAM | 87.46 | 1.53 | 0.02x |
| 1,024 | 64-QAM | 66.07 | 1.74 | 0.03x |
| 1,024 | 256-QAM | 63.59 | 1.88 | 0.03x |
| 10,000 | QPSK | 388.98 | 29.73 | 0.08x |
| 10,000 | 16-QAM | 256.41 | 17.94 | 0.07x |
| 10,000 | 64-QAM | 199.50 | 17.72 | 0.09x |
| 10,000 | 256-QAM | 165.29 | 17.89 | 0.11x |
| 100,000 | QPSK | 521.51 | 230.37 | 0.44x |
| 100,000 | 16-QAM | 327.96 | 135.78 | 0.41x |
| 100,000 | 64-QAM | 246.00 | 133.14 | 0.54x |
| 100,000 | 256-QAM | 197.47 | 124.47 | 0.63x |
| 1,000,000 | QPSK | 425.69 | 496.98 | 1.17x |
| 1,000,000 | 16-QAM | 289.46 | 401.33 | 1.39x |
| 1,000,000 | 64-QAM | 216.66 | 320.63 | 1.48x |
| 1,000,000 | 256-QAM | 165.70 | 252.86 | 1.53x |
| 10,000,000 | QPSK | 458.37 | 878.97 | 1.92x |
| 10,000,000 | 16-QAM | 295.78 | 506.90 | 1.71x |
| 10,000,000 | 64-QAM | 218.27 | 353.74 | 1.62x |
| 10,000,000 | 256-QAM | 168.20 | 284.73 | 1.69x |

### Metrics

- **MSym/s:** Millions of symbols processed per second.
- **Speedup:** CPU execution time / GPU execution time.
- **CPU:** NumPy vectorized implementation.
- **GPU:** OpenCL implementation, including memory transfers.

### Benchmark Methodology

- Perform warm-up iterations before recording measurements.
- Report median execution time across multiple iterations.
- Exclude OpenCL context initialization and kernel compilation.
- Verify numerical equivalence between CPU and GPU outputs.

## Analysis and Discussion

### CPU vs. GPU Performance

The benchmark results demonstrate the relationship between workload size and computational efficiency in heterogeneous computing. Across all four modulation schemes, the CPU outperforms the GPU for smaller workloads, while the GPU achieves higher throughput as the number of symbols increases.

For workloads of 100,000 symbols or fewer, the vectorized NumPy CPU implementations consistently outperform the OpenCL implementations. This behavior is consistent with the overhead associated with GPU computation, including:

- OpenCL buffer allocation
- Host-to-device data transfers
- Kernel dispatch latency
- Device-to-host data transfers
- Command queue synchronization

As the workload increases, these overhead costs are amortized across a larger number of symbols, allowing the GPU's parallel processing capabilities to provide a measurable performance advantage.

### CPU/GPU Performance Crossover

![GPU Speedup](results/plots/speedup.png)

All four modulation schemes exhibit a performance crossover between 100,000 and 1,000,000 symbols.

At 1,000,000 symbols, GPU acceleration provides performance improvements ranging from approximately 17% for QPSK to 53% for 256-QAM.

At 10,000,000 symbols, the following speedups are observed:

| Modulation | GPU Speedup | Throughput Improvement |
| --- | ---: | ---: |
| QPSK | 1.92x | 91.8% |
| 16-QAM | 1.71x | 71.4% |
| 64-QAM | 1.62x | 62.1% |
| 256-QAM | 1.69x | 69.3% |

These results suggest that adaptive selection between CPU and GPU processing could improve overall system performance. Smaller workloads could be processed on the CPU, while larger workloads could be offloaded to the GPU.

The exact crossover point is hardware- and implementation-dependent and requires additional benchmarking at intermediate workload sizes.

### Symbol Throughput

![Symbol Throughput](results/plots/symbol_throughput.png)

QPSK achieves the highest symbol throughput on both the CPU and GPU. As the modulation order increases, symbol throughput decreases.

At 10,000,000 symbols, the OpenCL implementations achieve the following throughput:

| Modulation | CPU (MSym/s) | GPU (MSym/s) |
| --- | ---: | ---: |
| QPSK | 458.37 | 878.97 |
| 16-QAM | 295.78 | 506.90 |
| 64-QAM | 218.27 | 353.74 |
| 256-QAM | 168.20 | 284.73 |

Higher-order modulation schemes require additional input bits and arithmetic operations to determine the in-phase (I) and quadrature (Q) components of each symbol in the current implementation.

The current QAM implementation uses a generalized Gray-coded mapping algorithm, which introduces additional computational complexity as the modulation order increases.

Differences in implementation, memory access patterns, and input data volume may also contribute to the observed throughput differences.

### Bit Throughput

![Bit Throughput](results/plots/bit_throughput.png)

Although higher-order modulation schemes achieve lower symbol throughput, they encode more bits per symbol.

Bit throughput is calculated as:

$$
R_b = R_s \log_2(M)
$$

Where:

- $R_b$ is the bit throughput.
- $R_s$ is the symbol throughput.
- $M$ is the modulation order.

At 10,000,000 symbols, the following bit processing throughput is achieved:

| Modulation | Bits/Symbol | CPU (Gbps) | GPU (Gbps) |
| --- | ---: | ---: | ---: |
| QPSK | 2 | 0.917 | 1.758 |
| 16-QAM | 4 | 1.183 | 2.028 |
| 64-QAM | 6 | 1.310 | 2.122 |
| 256-QAM | 8 | 1.346 | 2.278 |

Despite achieving the lowest symbol throughput, 256-QAM provides the highest bit throughput, reaching approximately 2.28 Gbps on the GPU.

This demonstrates the importance of evaluating both symbol throughput and bit throughput when analyzing digital modulation performance.

These measurements represent computational modulation throughput rather than achievable over-the-air network throughput. Actual wireless throughput depends on additional factors, including:

- Channel bandwidth
- Channel coding rate
- Signal-to-noise ratio (SNR)
- Number of spatial layers
- Resource allocation
- Protocol overhead

### Execution Time and Latency

![Execution Time](results/plots/execution_time.png)

Execution time is particularly important for real-time digital signal processing applications.

Execution time can be calculated from the measured symbol throughput:

$$
T = \frac{N}{R_s}
$$

Where:

- $T$ is the execution time in seconds.
- $N$ is the number of symbols.
- $R_s$ is the throughput in symbols per second.

For the QPSK implementation, the measured throughput corresponds to the following approximate execution times:

| Symbols | CPU Execution Time | GPU Execution Time |
| ---: | ---: | ---: |
| 1,024 | 7.02 µs | 478.50 µs |
| 10,000 | 25.71 µs | 336.36 µs |
| 100,000 | 191.75 µs | 434.08 µs |
| 1,000,000 | 2.35 ms | 2.01 ms |
| 10,000,000 | 21.82 ms | 11.38 ms |

The relatively consistent GPU execution times for smaller workloads suggest that fixed processing overhead dominates the actual modulation computation.

While larger workloads benefit from GPU acceleration, maximizing throughput alone may not satisfy the latency requirements of real-time wireless communication systems.

Future implementations should consider both processing throughput and execution latency when determining workload placement.

### GPU Kernel Performance

![Kernel Performance](results/plots/kernel_throughput.png)

End-to-end GPU performance includes more than the execution of the OpenCL kernel itself.

The total execution time can be conceptually represented as:

$$
T_{GPU} =
T_{validation} +
T_{allocation} +
T_{H2D} +
T_{dispatch} +
T_{kernel} +
T_{D2H} +
T_{sync}
$$

Where:

- $T_{validation}$ is the input validation time.
- $T_{allocation}$ is the memory allocation time.
- $T_{H2D}$ is the host-to-device transfer time.
- $T_{dispatch}$ is the kernel dispatch overhead.
- $T_{kernel}$ is the kernel execution time.
- $T_{D2H}$ is the device-to-host transfer time.
- $T_{sync}$ is the synchronization overhead.

These components may overlap depending on the hardware architecture and execution model.

Separately measuring kernel execution time allows computational performance to be distinguished from host-device communication and runtime overhead.

Comparing kernel-only throughput against end-to-end throughput can help identify potential optimization opportunities within the processing pipeline.

Additional profiling is required to quantify the contribution of each overhead component.

### Implications for 5G Physical Layer Processing

Digital modulation represents one component of a larger physical layer processing pipeline.

A simplified 5G NR OFDM-based transmitter may include:

1. Channel encoding
2. Rate matching
3. Scrambling
4. Digital modulation
5. Layer mapping and precoding
6. Resource element mapping
7. Inverse Fast Fourier Transform (IFFT)
8. Cyclic prefix insertion

Executing each processing stage independently on the GPU and transferring intermediate results back to the CPU may introduce unnecessary overhead.

A GPU-resident processing pipeline could reduce this overhead by allowing intermediate results to remain in device-accessible memory throughout multiple physical layer processing stages.

This architecture may improve overall throughput and latency by reducing buffer allocation, data transfers, and synchronization between processing stages.

However, modulation benchmarks alone are insufficient to establish whether the complete physical layer pipeline can satisfy real-time 5G NR processing requirements.

### Future Optimization Opportunities

Several optimization opportunities have been identified for future development.

| Optimization | Objective |
| --- | --- |
| Persistent OpenCL buffers | Reduce repeated memory allocation overhead |
| Constellation lookup tables | Reduce modulation arithmetic complexity |
| Specialized OpenCL kernels | Eliminate runtime modulation-order loops |
| Packed binary input | Reduce input memory bandwidth requirements |
| Vectorized memory operations | Improve memory access efficiency |
| Asynchronous execution | Overlap computation and data transfers where supported |
| Work-group optimization | Improve hardware utilization |
| GPU-resident processing | Reduce intermediate host-device transfers |
| Adaptive backend selection | Select CPU or GPU based on workload characteristics |
| Kernel fusion | Reduce kernel dispatch and intermediate memory overhead |
| Batched processing | Amortize runtime overhead across multiple workloads |

Future benchmarks will evaluate these optimizations individually to determine their impact on computational throughput, execution latency, and resource utilization.

### Future Benchmarking

Additional benchmarking will focus on the following areas:

- Identifying the CPU/GPU performance crossover for each modulation scheme.
- Comparing arithmetic-based modulation against lookup-table modulation.
- Comparing persistent and dynamically allocated OpenCL buffers.
- Evaluating packed and unpacked binary input representations.
- Measuring FFT and IFFT computational performance.
- Measuring OFDM waveform generation performance.
- Evaluating complete physical layer processing pipelines.
- Measuring execution time variability and tail latency.
- Evaluating power consumption and energy efficiency.
- Comparing performance across different CPU and GPU architectures.

### Benchmark Limitations

The current benchmark results are specific to the hardware, software environment, and implementations used during testing.

The CPU implementation uses vectorized NumPy operations, while the GPU implementation uses OpenCL kernels. Consequently, the results represent a comparison between two specific software implementations rather than the theoretical maximum computational capabilities of the CPU and GPU.

Additional limitations include:

- Performance measurements are hardware-dependent.
- The precise CPU/GPU crossover point has not been established.
- Power consumption and energy efficiency have not been measured.
- Execution time variability and tail latency have not been characterized.
- Higher-order modulation implementations have not been independently optimized.
- Individual GPU runtime overhead components have not been isolated.
- Complete OFDM and 5G NR physical layer processing performance has not yet been evaluated.
- Modulation processing throughput does not represent achievable wireless network throughput.

### Conclusion

The benchmark results demonstrate that OpenCL-based digital modulation can provide measurable performance improvements over vectorized CPU implementations for sufficiently large workloads.

Key findings include:

- All four modulation schemes exhibit a CPU/GPU performance crossover between 100,000 and 1,000,000 symbols.
- QPSK achieves the highest GPU symbol throughput at 878.97 MSym/s.
- QPSK achieves the maximum observed GPU speedup of 1.92x.
- 256-QAM achieves the highest GPU bit processing throughput at approximately 2.28 Gbps.
- CPU processing remains advantageous for smaller workloads.
- GPU runtime overhead appears to be a significant factor in end-to-end performance.

The results demonstrate that GPU acceleration is not universally advantageous. Workload size, computational complexity, memory bandwidth, and runtime overhead must be considered when designing heterogeneous signal processing systems.

These findings provide an experimental foundation for the continued development of a hardware-accelerated digital signal processing library, with future work focused on OFDM processing, FFT/IFFT acceleration, memory optimization, and real-time physical layer processing.