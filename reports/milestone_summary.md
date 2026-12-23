## Teacher-Student Knowledge Distillation Gap

| Model | Accuracy | Macro F1 | Parameters | Footprint | Accuracy Gap vs Teacher |
| --- | ---: | ---: | ---: | ---: | ---: |
| TeacherNet (ResMLP) | 0.7900 | 0.7602 | 18,051 | 70.5 KB | — |
| Distilled Student (FP32) | 0.8044 | 0.7830 | 307 | 1.20 KB | -1.44% |
| Distilled Student (INT8 C99) | 0.8025 | 0.7829 | 307 | 452 B | -1.25% |
| Scratch Student (No KD) | 0.8025 | 0.7760 | 307 | 1.20 KB | -1.25% |

## Energy per Delivered Packet (Held-Out WSN Episodes)

| Policy | Polling Required | PDR | Energy / Delivered Packet | Savings vs Polling |
| --- | :---: | ---: | ---: | ---: |
| Coordinator Polling Baseline | Yes | 0.774 | 0.6588 mJ | 0.0% |
| Teacher Policy (Upper Bound) | No (ref) | 0.845 | 0.3647 mJ | +44.6% |
| Distilled Student (FP32, On-Node) | No | 0.848 | 0.3607 mJ | +45.3% |
| Distilled Student (INT8, On-Node) | No | 0.846 | 0.3617 mJ | +45.1% |
| Scratch Student (No KD, On-Node) | No | 0.848 | 0.3604 mJ | +45.3% |
