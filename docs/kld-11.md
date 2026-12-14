# KLD-11 · Full Results / 전체 결과

Qwen4-35B-A3B, 349 documents, full vocabulary, with vLLM BF16 as the reference. KLD uses the reference distribution’s top 63 tokens plus a single bucket for the remaining probability mass. The overall score weights every evaluated token position equally. Top-1 agreement is the percentage of positions where the highest-scoring token matches the BF16 reference.

Qwen4-35B-A3B의 문서 349개 평가 결과입니다. 전체 어휘를 사용했으며 vLLM BF16을 기준으로 삼았습니다. 기준 분포의 상위 토큰 63개와 나머지 확률을 합친 항목으로 KLD를 계산하고, 전체 점수는 평가 위치별로 가중 평균했습니다. 1위 일치율은 가장 높은 점수를 받은 다음 토큰이 기준과 같은 위치의 비율입니다.

![Weight size and overall KLD for all 13 evaluated models](../assets/micrinf-kld-size-en.png)

## Results / 비교표

| Model | Base weights (GB) ↓ | Overall KLD ↓ | Top-1 agreement ↑ |
|:--|--:|--:|--:|
| Unsloth UD-IQ1_S | 9.8 | 0.4039 | 77.91% |
| Unsloth UD-IQ1_M | 10.8 | 0.3514 | 79.95% |
| Unsloth UD-IQ2_XXS | 11.9 | 0.2809 | 81.88% |
| Micrinf 2.5bit-Mac | 12.6 | 0.1906 | 85.36% |
| ISTA GSQ-RCO IQ2_S | 12.90¹ | 0.2773 | 81.66% |
| Unsloth UD-IQ2_XS | 13.0 | 0.2388 | 83.51% |
| ISTA GSQ-RCO IQ3_XXS | 15.05¹ | 0.1842 | 85.70% |
| Unsloth UD-Q2_K_XL | 16.2 | 0.1459 | 87.04% |
| Micrinf 3.8bit-Mac | 20.2 | 0.0898 | 90.96% |
| Unsloth UD-IQ4_XS | 20.5 | 0.0967 | 89.90% |
| Micrinf 5.2bit-Mac | 25.8 | 0.0645 | 92.55% |
| Unsloth UD-Q5_K_S | 25.9 | 0.0731 | 91.66% |
| Micrinf all-INT8 experts (reference) | 36.4 | 0.0579 | 92.77% |

¹ The ISTA-DASLab card lists GPU weights and token embeddings separately. IQ2_S is 11.88 + 1.02 = **12.90 GB**, and IQ3_XXS is 14.03 + 1.02 = **15.05 GB**. The corresponding first-shard sizes on disk are **13.39 GB** and **15.54 GB**. The KLD and top-1 columns come from Micrinf's evaluation. [ISTA-DASLab model card](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF#available-files)

Weights exclude the n-gram table. Micrinf sizes use the base model weights, excluding MTP. Unsloth sizes use its published weights-with-Engram-on-disk figures. These sizes describe weights across memory tiers. Engine buffers, the KV cache and total runtime memory use their own measures.

¹ ISTA-DASLab의 GPU 가중치와 토큰 임베딩을 합산했습니다. IQ2_S는 **12.90 GB**, IQ3_XXS는 **15.05 GB**입니다. 디스크에 내려받는 첫 번째 파일은 각각 **13.39 GB**, **15.54 GB**입니다. 표의 KLD와 1위 일치율은 Micrinf 자체 평가 결과입니다. [ISTA-DASLab 모델 카드](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF#available-files)
