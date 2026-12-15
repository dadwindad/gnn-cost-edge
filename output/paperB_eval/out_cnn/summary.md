# Control-topology matrix — ผลบน test split

- tolerance ±50 sample (±0.5 s @ 100 Hz)
- threshold เลือกจาก macro-F1 บน **val** ของแต่ละ run แล้วนำไปใช้กับ test
- decode / การนับ TP-FP-FN เหมือน step9 ทุกข้อ

| variant | seeds | P-F1 | S-F1 | macro-F1 | tr | epochs | ชนเพดาน |
|---|---|---|---|---|---|---|---|
| hvg | 1 | 0.9827 | 0.9580 | 0.9704 | 0.40 | 66 | 0/1 |

## สถิติกราฟ (เฉลี่ยจาก test traces)

| variant | edges | mean degree | mean edge len | isolated nodes |
|---|---|---|---|---|
| hvg | 11869 | 3.96 | 9.46 | 0.0 |
