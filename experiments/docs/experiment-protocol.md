## FairPath

Use a question like:

> Can a routing policy improve multilingual mathematical reasoning accuracy and cross-language parity compared with always using native-language reasoning?


I aim to define three primary baselines:

- Native: send the original question directly to the reasoning model.
    
- Pivot: translate the question to English, reason in English, and return the answer in the requested language.
    
- FairPath: choose between those paths using a routing policy.

| Metric                   | What it tells you                                 |
| ------------------------ | ------------------------------------------------- |
| Accuracy by language     | How often each route answers correctly            |
| Parity ratio             | Non-English accuracy relative to English          |
| Absolute accuracy gap    | Difference between English and each test language |
| Routing accuracy         | How often the router selects the better route     |
| Latency                  | How long a request takes                          |
| Cost per question        | Additional expense introduced by routing          |
| Translation failure rate | How often translation damages or obscures meaning |
