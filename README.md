# BreezyVoice

## NCDRCC 語音合成服務

本分支以 Coolify Docker Compose 部署。請先閱讀 [部署與復原手冊](COOLIFY_DEPLOYMENT.md)，尤其是舊統計檔搬移及首次管理員設定。下方上游展示站是第三方服務，請勿在展示站使用本站帳密或上傳內部素材。

1. 在本站首頁選「申請註冊」，填寫帳號及 12 至 128 字元的密碼。
2. 管理員登入後，打開「帳號管理」，核對申請者身分後選「核准」。帳號由申請者自行填寫，系統不寄驗證信。可停用或重新核准一般帳號。
3. 核准後登入，在「參考聲音」選男聲 1–3 或女聲 1–3，試聽並確認自動帶出的逐字稿，再上傳 UTF-8 CSV。也可選「自行上傳」，使用已獲授權的音檔並填入逐字稿。每次執行一份，其餘依受理順序排隊。看到「工作已受理」後可以關閉視窗。保留送出頁面則會在完成時自動下載 ZIP。
4. 點選「我的合成結果」，依 CSV 檔名、完成時間、筆數和大小辨認批次，可重新下載或按「刪除」並確認。每頁列出 10 筆。重新登入後也能查看自己的排隊順位、執行進度與近期失敗訊息。
5. 完成的 ZIP 會保留到本人手動刪除，重新登入或服務重啟後仍可取得。刪除會移除站上的 ZIP 和清單紀錄，無法從網站復原，已下載的副本不受影響。備份依管理者保留週期到期。僅工作建立者能查詢、下載或刪除，管理員能查看檔名和執行狀態，無法開啟其他帳號的 ZIP。
6. ZIP 內的 manifest.csv 含合成文字，請妥善管理。自行上傳的參考音檔和逐字稿在工作結束後清除。排隊或合成中遇服務重啟需重新送出。停用帳號會阻止後續存取，已開始的運算仍會完成，排隊工作輪到時會再確認帳號是否核准。

部署前可在開發環境執行 `docker compose config --quiet` 和 `docker compose build`。需提供測試用 `DATABASE_URL`。正式環境由管理者在 Coolify 設定，不要把帳密提交至 Git。

### 背景排隊與管理員監看

網站透過 `POST /v1/batch/jobs` 送件，依通過檢查並受理的順序處理。預設一次合成一份，另可等候 10 份，每份可包含多筆文字。新工作不會打斷先前的工作，隊列滿時請稍後再送出。同步 API `/v1/audio/speech` 與 `/v1/batch/speech` 共用同一個執行名額，忙碌時仍回 HTTP 429。若要離線等候，請用網站或背景批次端點。

管理員可點「服務監看」，每 5 秒更新最近 90 秒有連線的帳號、目前執行的 CSV、WAV 檔名、完成筆數、排隊順位及最近 10 份仍保留的已完成批次。關閉頁面後，帳號可能短暫列在線上。使用者的合成結果仍限本人存取。請避免把敏感資訊寫入檔名。

錯誤紀錄列出時間、帳號、階段、可取得的檔名及錯誤摘要。選檔超限時網頁只回報錯誤類別，不傳檔名或檔案內容。資料庫保留最近 500 筆，管理頁顯示最新 50 筆。管理頁不提供原始例外堆疊、逐字稿、合成內容或音檔。

### 批次輸入限制

- 參考音檔最長 **30 秒**，建議使用 5～10 秒的清晰單人錄音。超長或無法解碼的檔案會被拒絕，系統不會自動裁切。若自行剪輯，請同步修改逐字稿。
- 每個 CSV 最多 **100 筆**非空白合成文字，每段最多 **500 字**。標題列不計，文字去除首尾空白後計算，標點也算。引號內的逗號和換行屬於同一筆。
- 選檔時網頁先檢查。若瀏覽器無法取得音檔長度，或 CSV 大於 1 MiB，該檔改由伺服器檢查。批次請求總量仍以 32 MiB 為限。伺服器一律再次檢查，任一項超限就拒絕整批，不建立工作、不計入合成次數，也不會產生部分結果。

### 內建臺灣華語

六組為 [數位產業署 Taiwan-Tongues 示範語料](https://huggingface.co/datasets/adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-zhtw-sample) 中的 Common Voice 22.0 原始錄音片段，文字及錄音均標示 CC0 1.0。試聽播放參考音檔，合成結果會因輸入和模型而不同。不得嘗試辨識錄音者，請標示 AI 合成，勿冒名或暗示本人背書。詳見[來源、處理與使用說明](web/voices/SOURCES.md)。

核准並登入後可用 `GET /v1/voices` 取得清單，用 `GET /v1/voices/{voice_id}/audio` 試聽。批次 `POST /v1/batch/jobs` 和 `POST /v1/batch/speech` 的表單可只傳 `batch_csv` 及 `voice_id`（例如 `female-2`），伺服器依編號取用音檔和逐字稿。自行上傳時改傳 `batch_csv`、`speaker_prompt_audio` 和 `speaker_prompt_text_transcription`。單筆 `POST /v1/audio/speech` 也可在 JSON 加上 `voice_id`，省略時沿用原本的預設聲音。所有 POST 都需登入 Cookie 和 `X-BV-Request: 1`。

### WAV 句尾處理

網站批次、單筆 API 及命令列共用相同流程。若合成文字缺少句末標點，系統會在推論前補上句號。已指定的注音會保留，注音預測長度異常時改用完整原文。這些調整不改寫 CSV 的原文或參考音檔。

如果最後 40 毫秒仍有持續且明顯的音量，系統預設會重試最後一句一次。只有新版本多出一段有效訊號、結尾較安靜且長度合理才會採用。可在環境變數設 `TTS_RETRY_ACTIVE_END=false` 關閉重試。最後在每個 WAV 末端加 0.3 秒靜音，保留原有取樣。此檢查無法辨識實際說出的文字，若模型提前停在前一個字並已安靜收尾，仍可能漏念。

變更只適用於重新合成的檔案。舊 ZIP 繼續保留，命令列批次若已有同名 WAV 會跳過，重測請指定新的輸出目錄。

## 上游專案介紹

BreezyVoice is a voice-cloning text-to-speech system specifically adapted for Taiwanese Mandarin, highlighting phonetic control abilities via auxiliary 注音 (bopomofo) inputs. BreezyVoice is partially derived from [CosyVoice](https://github.com/FunAudioLLM/CosyVoice). BreezyVoice is part of the [Breeze2 family](https://huggingface.co/collections/MediaTek-Research/breeze2-family-67863158443a06a72dd29900)

<img src="https://raw.githubusercontent.com/mtkresearch/BreezyVoice/main/images/flowchart.png" alt="flowchart" width="700"/>

🚀 **Try out our interactive [UI playground](https://huggingface.co/spaces/Splend1dchan/BreezyVoice-Playground) now!** 🚀 

🚀 **[立即體驗 BreezyVoice 語音合成](https://huggingface.co/spaces/Splend1dchan/BreezyVoice-Playground) !** 🚀 

Or visit one of these resources:  
- [Playground (CLI Inference)](https://www.kaggle.com/code/a24998667/breezyvoice-playground)  
- [Model](https://huggingface.co/MediaTek-Research/BreezyVoice/tree/main)  
- [Paper](https://arxiv.org/abs/2501.17790) 


Repo Main Contributors: Chia-Chun Lin, Chan-Jan Hsu

## Features
🔥 BreezyVoice outperforms competing commercial services in terms of naturalness.



<img src="https://raw.githubusercontent.com/mtkresearch/BreezyVoice/main/images/comparisons.png" alt="comparisons" width="350"/>

 🔥 BreezyVoice is highly competitive at code-switching scenarios.

| Code-Switching Term Category        | **BreezyVoice**  | Z | Y | U | M |
|-------------|--------------|---|---|---|---|
| **General Words** | **8**            | 5 | **8** | **8** | 7 |
| **Entities**| **9**         | 6 | 4 | 7 | 4 |
| **Abbreviations**   | **9**            | 8 | 6 | 6 | 7 |
| **Toponyms**| 3            | 3 | **7** | 3 | 4 |
| **Full Sentences**| 7           | 7 | **8** | 5 | 3 |

🔥 BreezyVoice supports automatic 注音 annotation, as well as manual 注音 correction (See Inference).


## 本機命令列推論

下列 CLI 供本機研究環境使用。伺服器由 Dockerfile 安裝 `requirements-server.txt`，另有精簡的 API 測試依賴 `requirements-web.txt`。原始 CLI 套件組合保留在 `requirements.txt`，需要 Linux x86_64 和 Python 3.10。

```sh
git clone https://github.com/Tedliu13/BreezyVoice.git
cd BreezyVoice
python -m pip install -r requirements.txt
```

## Inference

UTF8 encoding is required:

``` sh
export PYTHONUTF8=1
```
---
**Run single_inference.py with the following arguments:**

- `--content_to_synthesize`:
    - **Description**: Specifies the content that will be synthesized into speech. Phonetic symbols can optionally be included but should be used sparingly, as shown in the examples below:
    - Simple text: `"今天天氣真好"`
    - Text with phonetic symbols: `"今天天氣真好[:ㄏㄠ3]"`

- `--speaker_prompt_audio_path`:
  - **Description**: Specifies the path to the prompt speech audio file for setting the style of the speaker. Use your custom audio file or our example file:
    - Example audio: `./data/tc_speaker.wav`

- `--speaker_prompt_text_transcription` (optional):
  - **Description**: Specifies the transcription of the speaker prompt audio. Providing this input is highly recommended for better accuracy. If not provided, the system will automatically transcribe the audio using Whisper.
  - Example text for the audio file: `"在密碼學中，加密是將明文資訊改變為難以讀取的密文內容，使之不可讀的方法。只有擁有解密方法的對象,經由解密過程才能將密文還原為正常可讀的內容。"`

- `--output_path` (optional):
  - **Description**: Specifies the name and path for the output `.wav` file. If not provided, the default path is used.
  - **Default Value**: `results/output.wav`
  - Example: `[your_file_name].wav`

- `--model_path` (optional):
  - **Description**: Specifies the pre-trained model used for speech synthesis.
  - **Default Value**: `MediaTek-Research/BreezyVoice`

**Example Usage:**

``` bash
bash run_single_inference.sh
```

``` python
# python single_inference.py --text_to_speech [text to be converted into audio] --text_prompt [the prompt of that audio file] --audio_path [reference audio file]
python single_inference.py --content_to_synthesize "今天天氣真好" --speaker_prompt_text_transcription "在密碼學中，加密是將明文資訊改變為難以讀取的密文內容，使之不可讀的方法。只有擁有解密方法的對象,經由解密過程才能將密文還原為正常可讀的內容。" --speaker_prompt_audio_path "./data/example.wav"
```

``` python
# python single_inference.py --text_to_speech [text to be converted into audio] --audio_path [reference audio file]
python single_inference.py --content_to_synthesize "今天天氣真好[:ㄏㄠ3]" --speaker_prompt_audio_path "./data/example.wav"
```

---

**Run `batch_inference.py` with the following arguments:**

- `--csv_file`:
  - **Description**: Path to the CSV file that contains the input data for batch processing.
  - **Example**: `./data/batch_files.csv`

- `--speaker_prompt_audio_folder`:
  - **Description**: Path to the folder containing the speaker prompt audio files. The files in this folder are used to set the style of the speaker for each synthesis task.
  - **Example**: `./data`

- `--output_audio_folder`:
  - **Description**: Path to the folder where the output audio files will be saved. Each processed row in the CSV will result in a synthesized audio file stored in this folder.
  - **Example**: `./results`

**CSV File Structure:**

The CSV file should contain the following columns:

- **`speaker_prompt_audio_filename`**:
  - **Description**: The filename (without extension) of the speaker prompt audio file that will be used to guide the style of the generated speech.
  - **Example**: `example`

- **`speaker_prompt_text_transcription`**:
  - **Description**: The transcription of the speaker prompt audio. This field is optional but highly recommended to improve transcription accuracy. If not provided, the system will attempt to transcribe the audio using Whisper.
  - **Example**: `"在密碼學中，加密是將明文資訊改變為難以讀取的密文內容，使之不可讀的方法。"`

- **`content_to_synthesize`**:
  - **Description**: The content that will be synthesized into speech. You can include phonetic symbols if needed, though they should be used sparingly.
  - **Example**: `"今天天氣真好"`

- **`output_audio_filename`**:
  - **Description**: The filename (without extension) for the generated output audio. The audio will be saved as a `.wav` file in the output folder.
  - **Example**: `output`

**Example Usage:**

``` bash
bash run_batch_inference.sh
```
```bash
python batch_inference.py \
  --csv_file ./data/batch_files.csv \
  --speaker_prompt_audio_folder ./data \
  --output_audio_folder ./results
```

## 網站與 API

登入後點選「CSV 範例」旁的「範例下載」，開啟 `csv-sample.csv`，將 `text` 欄的三筆範例換成需要合成的文字，另存為 CSV UTF-8。新 ZIP 的 `manifest.csv` 使用 UTF-8 BOM，方便直接用 Excel 開啟。舊 ZIP 如遇亂碼，可在 Excel 的「資料」選擇「從文字/CSV」，指定 UTF-8 匯入，無須重新合成。

網站呼叫 `POST /v1/batch/jobs` 建立工作，輪詢進度後下載含 WAV 和 `manifest.csv` 的 ZIP。CSV 文字欄可命名為 `text`、`content_to_synthesize`、`content` 或 `input`。可選檔名欄為 `filename`、`output_audio_filename`、`output_filename`、`id` 或 `name`。

```csv
filename,text
intro,今天天氣真好
```

已登入的建立者可用 `GET /v1/batch/jobs?offset=0` 查詢已完成結果，以 `GET /v1/batch/jobs/{job_id}/download` 下載，或用 `DELETE /v1/batch/jobs/{job_id}` 刪除。刪除需附 `X-BV-Request: 1`。同步串接端點 `/v1/batch/speech` 仍直接回傳 ZIP，不建立歷史紀錄。

原本共用的 `API_KEY` 已取消。所有 `/v1` 路由都要求已核准帳號的登入 Cookie。程式串接需先 `POST /auth/login`，傳送含 `username`、`password` 的 JSON，沿用同一個 HTTPS 用戶端及 Cookie，最後 `POST /auth/logout`。每個 POST 都要送出 `X-BV-Request: 1` 及 Content-Length。單筆端點保留 `POST /v1/audio/speech` 的請求格式。可安裝 `httpx`，執行 `python openai_api_inference.py`，依提示登入。若測試其他站台，可指定 `BREEZYVOICE_URL` 為信任的 HTTPS 網址。

### 開發測試

使用獨立虛擬環境，並將 `BV_TEST_DATABASE_URL` 設為可建立 schema 的拋棄式 PostgreSQL 18 測試庫。測試會新增隨機命名的 schema，請勿指向正式資料庫。未提供時只執行不需資料庫的測試。波形測試需要 torch 和 torchaudio，使用現有的 `data/example.wav` 檢查末段重試與 WAV 讀寫，未安裝時會略過。

```sh
python -m pip install -r requirements-web.txt httpx
python -m unittest discover -s tests -v
```

---

If you like our work, please cite:

```
@article{hsu2025breezyvoice,
  title={BreezyVoice: Adapting TTS for Taiwanese Mandarin with Enhanced Polyphone Disambiguation--Challenges and Insights},
  author={Hsu, Chan-Jan and Lin, Yi-Cheng and Lin, Chia-Chun and Chen, Wei-Chih and Chung, Ho Lam and Li, Chen-An and Chen, Yi-Chang and Yu, Chien-Yu and Lee, Ming-Ji and Chen, Chien-Cheng and others},
  journal={arXiv preprint arXiv:2501.17790},
  year={2025}
}
@article{hsu2025breeze,
  title={The Breeze 2 Herd of Models: Traditional Chinese LLMs Based on Llama with Vision-Aware and Function-Calling Capabilities},
  author={Hsu, Chan-Jan and Liu, Chia-Sheng and Chen, Meng-Hsi and Chen, Muxi and Hsu, Po-Chun and Chen, Yi-Chang and Shiu, Da-Shan},
  journal={arXiv preprint arXiv:2501.13921},
  year={2025}
}
@article{du2024cosyvoice,
  title={Cosyvoice: A scalable multilingual zero-shot text-to-speech synthesizer based on supervised semantic tokens},
  author={Du, Zhihao and Chen, Qian and Zhang, Shiliang and Hu, Kai and Lu, Heng and Yang, Yexin and Hu, Hangrui and Zheng, Siqi and Gu, Yue and Ma, Ziyang and others},
  journal={arXiv preprint arXiv:2407.05407},
  year={2024}
}
```
