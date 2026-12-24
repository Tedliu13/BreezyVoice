# 臺灣華語參考錄音

來源為數位產業署 [Taiwan-Tongues-ASR-CE 臺灣華語示範語料集](https://huggingface.co/datasets/adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-zhtw-sample/tree/ae716234c7188e2b87431b7c1a8a18036819b334)，原始錄音和句子來自 Mozilla Common Voice 22.0（zh-TW）。逐筆核對錄音與文字的授權欄位均為 [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/deed.zh-hant)，參見[資料集附帶條款](https://huggingface.co/datasets/adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-zhtw-sample/blob/main/LICENSE)。

依資料集說明，不得嘗試識別錄音者。CC0 不代表錄音者同意仿冒本人、代言或背書，亦不排除隱私、聲音等相關權利。請標示 AI 合成，勿讓人誤認錄音者親自說過合成內容。需要明確授權的用途請選用另行取得同意的素材。

## 如何核對

`voices.json` 的 `source_indices` 依播放順序列出 `test/test-000000.tar` 內的樣本編號。例如 165 對應 `test-000000165.mp3` 與同名的 `.txt`、`.json`。以封存包內同名檔配對，再用原檔路徑與 `test.tsv` 交叉核對。編號並非 TSV 行號。

每組片段來自同一個匿名貢獻者，六組的貢獻者代碼不同。僅使用有填寫成人年齡區間及性別的錄音，男聲與女聲依資料欄位分組，不保存貢獻者代碼。原始素材為分開朗讀的句子，並非連續談話。已裁掉多餘停頓和部分按鍵聲、短淡入淡出、串接及調整峰值，轉成 16 kHz 單聲道 PCM 16 位元 WAV。逐字稿保留原句並加上句號。介面試聽的是這些整理過的真人錄音。
