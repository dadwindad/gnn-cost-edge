# Control-topology matrix — ผลบน test split

- tolerance ±50 sample (±0.5 s @ 100 Hz)
- threshold เลือกจาก macro-F1 บน **val** ของแต่ละ run แล้วนำไปใช้กับ test
- decode / การนับ TP-FP-FN เหมือน step9 ทุกข้อ

| variant | seeds | P-F1 | S-F1 | macro-F1 | tr | epochs | ชนเพดาน |
|---|---|---|---|---|---|---|---|
| dilated | 1 | 0.9603 | 0.9240 | 0.9421 | 0.60 | 80 | 0/1 |
| dilated_matched | 1 | 0.9133 | 0.8608 | 0.8871 | 0.65 | 70 | 0/1 |
| fc6 | 1 | 0.9066 | 0.7655 | 0.8361 | 0.70 | 82 | 0/1 |
| hvg | 1 | 0.8644 | 0.7472 | 0.8058 | 0.60 | 94 | 0/1 |
| hvg_long50 | 1 | 0.7975 | 0.7094 | 0.7535 | 0.55 | 97 | 0/1 |
| hvg_rand50 | 1 | 0.5744 | 0.5171 | 0.5457 | 0.55 | 43 | 0/1 |

## สถิติกราฟ (เฉลี่ยจาก test traces)

| variant | edges | mean degree | mean edge len | isolated nodes |
|---|---|---|---|---|
| dilated | 35937 | 11.98 | 10.48 | 0.0 |
| dilated_matched | 11981 | 3.99 | 9.49 | 0.0 |
| fc6 | 35979 | 11.99 | 3.50 | 0.0 |
| hvg | 11869 | 3.96 | 9.46 | 0.0 |
| hvg_long50 | 5934 | 1.98 | 17.92 | 1444.6 |
| hvg_rand50 | 5934 | 1.98 | 9.44 | 660.4 |
