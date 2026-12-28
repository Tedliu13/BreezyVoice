# BreezyVoice 部署與復原手冊

## 1. 上線前先盤點資料

這是單一 FastAPI 服務，使用外部 PostgreSQL 18。舊版使用選填的共用 API Key，沒有可直接轉入的使用者清單。舊部署的掛載與資料量需要由管理者現場核對。

- 先查明舊 Railway 或 Compose 服務實際的 `STATS_FILE_PATH`、模型來源、掛載名稱和自訂參考音檔。舊 Compose 使用 `hf-cache`，容器路徑為 `/root/.cache/huggingface/`。即使沒有掛載，也要在關閉舊容器前檢查可寫層。先停止接收新工作，等批次完成並保存需要的下載。
- **切換前**由管理者匯出舊統計檔 `breezyvoice-stats.json`、自訂音檔、無法重新取得的模型和成果。記錄檔案大小、SHA-256、兩項累計值與來源，將備份加密並複製到異地。主機備份區限 `/data/backups/breezyvoice/`。確認可還原後才可切換。不要刪除或覆蓋舊掛載。
- 在新服務尚未開放流量時，由管理者把已驗證的統計檔複製至**新** `app-state` 的 `/state/breezyvoice-stats.json`，確認 UID/GID 10001 可讀寫，建議檔案模式 0600。若目的已有統計，先分別備份並核對期間，不可直接覆蓋或相加。重啟服務後登入對照 `usage_count` 與 `converted_files_count`。無歷史統計才從零開始。新掛載不會自動搬移舊內容。
- 公開模型預設重新下載。若舊服務使用自訂模型或音色，先確認授權、備份與存取方式，再由管理者規劃獨立唯讀資料掛載。目前設定只包含隨專案提供的 `data/example.wav`。

### 從一小時暫存版升級

先請使用者在舊服務停止前下載要保留的舊 ZIP。舊檔及擁有者資料分別在 tmpfs 和舊行程記憶體內，不能在重啟後自動轉入。請先備份現有 PostgreSQL 和 app-state，再以同一資源和相同掛載更新。無需新增環境變數或更換卷。升級後可使用 `python -m accounts migrate` 重複建置缺少的表與索引。

## 2. Coolify 管理者設定

1. 在同一 destination 建立獨立 **PostgreSQL 18** Resource，持久路徑 `/var/lib/postgresql`，僅限內部網路。使用專屬空資料庫和專屬帳號，給予該 schema 建表、索引及日常資料讀寫權，不需要超級使用者權限或 extensions。不要讓新映像直接掛載舊版資料庫。
2. 從 GitHub 的 `Tedliu13/BreezyVoice` 選已審核的分支與提交，建立 Application，Build Pack 選 **Docker Compose**，根目錄 `/`，Compose 檔 `/docker-compose.yaml`。不要另建資料庫容器、host port、反向代理或在 Persistent Storage 介面覆蓋本檔掛載。
3. 在 Advanced 的 Docker Compose 網路設定勾選 **Connect to predefined network**，確認可解析 PostgreSQL Internal URL 的主機名稱。預覽環境須另用測試資料庫及帳密。參考 [Coolify Compose 文件](https://coolify.io/docs/applications/builds/docker-compose)。
4. 在 Coolify 以執行期變數填入下表。敏感值不可當成 build argument，勿提交 `.env`。使用完整 Internal URL，密碼若含 URI 保留字須正確編碼。若值含 Compose 插值字元，請確認以原值注入。
5. 由獲授權管理者在 Coolify 介面部署，或由核准的 GitHub push/webhook 觸發。先在受限測試網域驗證。正式服務選 `app`，網域欄指定 `https://breezyvoice.apps.ncdrcc.com:8080`，其中 8080 是容器目的埠。使用者開啟 **https://breezyvoice.apps.ncdrcc.com**，由 Traefik 提供 HTTPS。
6. 首次登入確認可管理帳號後，從 Coolify 移除初始管理員兩個變數，再重新部署並確認舊密碼仍可登入。帳號存在時不會被啟動程式改密碼。管理員需自行安全保存密碼，沒有寄信、重設密碼或自動核准功能。

| 變數 | 用途與預設 |
|---|---|
| `DATABASE_URL` | 必填，秘密值，PostgreSQL Internal URL。不可填外網位址或 localhost |
| `ADMIN_USERNAME` | 初次建帳必填。3 到 64 個英數字或 `._@-`，英數字開頭，統一小寫 |
| `ADMIN_PASSWORD` | 初次建帳必填，秘密值。12 到 128 字元，建議密碼管理器產生獨立長密碼 |
| `MODEL_PATH` | 選填，預設 MediaTek-Research/BreezyVoice。只允許管理者指定可信任模型，載入 YAML 和權重會執行模型程式 |
| `BATCH_QUEUE_LIMIT` | 選填，預設 10，範圍 1 至 50。只計等待中的批次，執行中的一份另計 |
| `ENABLE_BUILTIN_VOICES` | 選填，預設 true。設為 false 並重新部署可關閉內建選單、試聽與以編號合成，仍可自行上傳 |
| `SPEAKER_PROMPT_AUDIO_PATH`、`SPEAKER_PROMPT_TEXT_TRANSCRIPTION` | 選填，單筆 API 預設示例音檔及逐字稿，兩者須相符。詳見 .env.example |
| `TTS_RETRY_ACTIVE_END` | 選填，預設 true。最後 40 毫秒仍有明顯聲音時最多重試最後一句一次，單句工作最壞情況需推論兩次。設 false 可關閉重試 |
| `PRELOAD_MODEL` | 選填，預設 false，首次請求才下載模型。預載時須依下載時間調整健康檢查寬限期 |
| `IDLE_UNLOAD_SECONDS` | 選填，預設 600 秒，0 表示保持載入 |

映像內固定 `HF_HOME=/cache/huggingface`、`G2PW_DIR=/cache/G2PWModel`、`STATS_FILE_PATH=/state/breezyvoice-stats.json`。維持 Compose 內部 8080。舊共用金鑰不再授權任何請求。

## 3. 建置、遷移及資源

| 項目 | 設定 |
|---|---|
| 開發環境驗證與建置 | `docker compose config --quiet`、`docker compose build`，先設測試用 DATABASE_URL |
| 啟動 | Dockerfile CMD 為 `python api.py`，監聽 `0.0.0.0:8080`。單一 replica、單一 Uvicorn worker |
| Migration | 容器中執行 `python -m accounts migrate`，可重複執行。啟動時會以交易及鎖建立缺少的 bv_users、bv_sessions、bv_batch_results、bv_error_log 和索引，補上可為空的 bv_sessions.last_seen_at，不刪表。升級帳號須有 ALTER 自有資料表的權限。無管理員且缺初始設定時啟動會失敗 |
| Health check | 容器內 GET `http://127.0.0.1:8080/healthz`，只檢查網站與資料庫讀取。每 30 秒、逾時 5 秒、重試 3 次、啟動寬限 120 秒。合成需另外實測 |
| 資源 | Linux amd64，UID/GID 10001。上限 4 CPU、12 GiB RAM，包含暫存記憶體。預估映像與快取先保留 20 GiB，資料庫先留 1 GiB 並監控，實際用量依模型、帳號與備份成長 |
| 工作與日誌 | 同時執行 1 份。網站批次預設另等候 10 份，隊列滿回 429。同步 API 忙碌時回 429。每批最多 100 筆、每筆 500 字，逐字稿上限 1000 字，批次請求含檔案共 32 MiB。json-file 每檔 10 MiB，保留 3 檔。restart 為 unless-stopped |

預設採 CPU，適用未分配 GPU 的共用主機，處理速度須實測。僅在管理者已核准 NVIDIA 裝置與相容驅動時，才使用 **兩檔合併**的 GPU 設定。開發環境可用 `docker compose -f docker-compose.yaml -f compose.gpu.yaml config` 核對，合併後建置 cu124 版本並要求一張 GPU。若 Coolify 只讀單一檔案，須在另行審核的部署分支將 override 合入主檔。不要單獨指定 override 或手動在正式 VM 啟動 Compose。

建置需要 Ubuntu、PyPI、PyTorch 與 ModelScope 套件來源。首次合成需要 Hugging Face 模型、g2pW 及其 tokenizer。保留 Python 3.10 是為了相容 ttsfrd 的 cp310 Linux wheel，使用 Ubuntu 22.04 發行版套件。升級前須驗證語音前處理和模型載入。預設模型固定於 [e33b502](https://huggingface.co/MediaTek-Research/BreezyVoice/commit/e33b502e0ac21c16b0ee0d00df66ac3fa737393d)。上游程式比對基準為 [d592c9d](https://github.com/mtkresearch/BreezyVoice/commit/d592c9d3e8927a0f53f68616387060dcd32a05ea)。

### 排隊與服務監看

- 部署前停止受理新工作，等管理員的「執行與排隊」清空，再配對備份資料庫與 app-state。先在隔離環境驗證舊資料庫升級及還原。維持單一行程與單一副本，避免各自建立獨立隊列。這次沿用 PostgreSQL 18，無額外 extensions、服務或掛載。
- 網站批次在音檔和 CSV 驗證後排隊，按受理順序執行。每份等待中的 30 秒單聲道 16 kHz 浮點音訊約 1.83 MiB，另有文字、檔名及物件成本。關閉視窗或登出不會取消工作。工作開始前複查帳號。服務重啟或重建會中斷尚未完成的工作，無法從備份續跑。只有完成的 ZIP 和結果索引會持久保存。
- 管理員可用「服務監看」或 `GET /admin/monitor`。每 5 秒更新。線上帳號按有效登入且最近 90 秒曾連線判定，同帳號多視窗合併，活動時間最多每 15 秒更新一次。可查看目前工作與最近 10 份完成紀錄，不能下載他人的成果。一般帳號僅能從 `/v1/runtime/status` 的 `my_jobs` 查看自己的未完成工作及近一小時的失敗狀態。
- `bv_error_log` 保留最近 500 筆，畫面顯示最近 50 筆。涵蓋登入後選檔超限、合成請求驗證、工作執行與結果存取錯誤。相同帳號同類選檔錯誤一分鐘內合併。紀錄只含時間、帳號關聯、階段、安全摘要與可取得的工作編號、檔名。使用者刪除成果後，錯誤紀錄可能仍含檔名。限制資料庫及備份存取。網路中斷、代理拒收或資料庫不可用時，請另查 Coolify 日誌。
- 驗收時以兩個帳號同時送出不同 CSV，確認第一份持續執行、第二份顯示順位，第二人關閉視窗後再登入能看到自己的進度與 ZIP。確認前一份失敗後仍繼續下一份。一般帳號請求管理頁 API 須回 403，未登入須回 401。以測試帳號送出超限資料，核對錯誤紀錄不含文字與憑證。

### 內建臺灣華語

「自行上傳」的音檔最長 30 秒，建議 5～10 秒。切換至內建聲音時隱藏上傳提示。自行指定單筆 API 預設音檔時也請遵守此上限。沿用既有音訊套件，無新增環境變數、資料表或掛載。

六個 WAV 和 `web/voices/voices.json` 共約 1.3 MB，隨映像的 `COPY web ./web` 打包。部署時請保留 `.dockerignore` 的六個 WAV 和清單例外。無須另下載語料、設定金鑰、改掛載或變更資料表。重建相同版本即可復原內建音檔。停用功能不會從映像刪除檔案。

- 部署前由管理者核對[來源及使用範圍](web/voices/SOURCES.md)。CC0 未表示錄音者同意具名仿聲、代言或其他涉及人格權的用途。對外發布請清楚標示 AI 合成，正式代言或需特定授權時請使用另獲明確同意的素材。
- 未登入請求 `/v1/voices` 和 `/v1/voices/male-1/audio` 須回 401。以已核准一般帳號逐一試聽三男三女，核對逐字稿並以同一份 CSV 實測六組音色、發音及句尾。切回自行上傳時須可繼續使用自訂素材。關閉選單時清單應為空，試聽和指定內建編號均應回 404。
- 內建錄音只作為參考，介面播放的是原錄音。請不要將使用者上傳檔案或未核准素材放進 Git 或映像。

### 批次限制驗收

1. 在測試環境使用 30 秒的 WAV、100 筆合成文字、每段 500 字以內的 UTF-8 CSV 驗證可送出。另以引號包住逗號及換行，確認同一段不會被拆開。空白文字略過。
2. 分別改用超過 30 秒的音檔、101 筆非空白文字、其中一段 501 字的 CSV。檢查錯誤訊息是否指出音檔長度建議、筆數上限或超長段落與字數。換回有效檔案應可重新送出。
3. 選檔時瀏覽器會先檢查可讀取的音檔長度與不超過 1 MiB 的 CSV。所有請求仍須通過伺服器驗證。直接測試已登入的 /v1/batch/jobs 與 /v1/batch/speech，超限應回 HTTP 400，不啟動合成、不新增 ZIP 或計次。原有 32 MiB 請求限制仍優先適用。參考音檔依原取樣率解碼檢查，最多讀取 30 秒加一個取樣點來判斷超限，工作只接收驗證後的音訊。

### CSV 驗收

範例檔 `web/csv-sample.csv` 隨映像打包，無需新增環境變數或掛載。更新時需保留 `.dockerignore` 的單檔例外。部署後以一般帳號點選「範例下載」，確認可取得三筆文字，未登入存取 `/v1/batch/csv-sample.csv` 應回 401。使用範例檔測試合成，以 Excel 開啟新 ZIP 中的 `manifest.csv` 核對中文。同步與背景批次都使用 UTF-8 BOM 及 CRLF，不回寫舊 ZIP。

### 句尾驗收

本次變更無新增資料表或掛載。每個新 WAV 末端附加 6,615 個 22,050 Hz 靜音取樣，未壓縮單聲道 16 位元 PCM 每檔增加約 13 KiB。既有 ZIP 不會重新處理。

管理者部署測試版本後，以同一參考音檔及逐字稿分別合成「今天天氣真好」、「今天天氣真好。」、「今天天氣真好[:ㄏㄠ3]」及原先有問題的句子。各測數次，下載單筆 WAV 和批次 ZIP，確認最後一字完整、沒有漏讀或重複，並比較開關重試的耗時。播放檔尾安靜、健康檢查成功都無法證明最後一字正確。

## 4. 掛載與資料保存

| type | source | destination | read-only | 用途 |
|---|---|---|---|---|
| volume | model-cache | /cache | 否 | Hugging Face、g2pW 等可再下載內容，須確認來源可用後才可重建 |
| volume | app-state | /state | 否 | 累計統計 JSON 及 /state/batch-results/ 下的已完成 ZIP，需備份 |
| tmpfs | 記憶體，上限 2 GiB | /tmp | 否 | 參考音檔及請求暫存，僅 UID 10001 可用，容器停止即失效 |
| Coolify 獨立 PostgreSQL volume | 由管理者確認實際名稱 | /var/lib/postgresql | 否 | 帳號、密碼雜湊、審核及登入狀態、批次結果索引與錯誤紀錄，應用不直接掛載 |

無 bind mount，無共用資料集、公開資料庫埠、特權、host network 或 Docker socket。Docker named volume 的實際名稱可能含資源前綴。模型和統計目錄由映像預建，首次部署請驗證容器使用者可寫。執行中的進度留在單一行程，重啟不能續跑。自行上傳的參考音檔暫存副本在解碼後清除，背景工作結束後釋放音訊記憶體，本人可查詢一小時內的失敗訊息，管理員的錯誤紀錄另存在 PostgreSQL。

已完成的網站批次 ZIP 保存在統計檔同層的 `batch-results/<job_id>.zip`。PostgreSQL 的 `bv_batch_results` 保存擁有者、原始 CSV 檔名、筆數、大小與完成時間。兩者須成對保存。使用者可在「我的合成結果」手動刪除自己的 ZIP 和索引，沒有自動過期或容量清除。管理員停用帳號不會刪除結果。完成檔含生成語音和合成文字，請限制備份存取及加密。

容量以每日新增 ZIP 總量扣除本人刪除量估算。例如每天 100 批、每批 10 MiB 且無刪除，30 天約增加 29.3 GiB，備份另計。管理者應監控 /state 所在磁碟，建議 80% 告警。空間不足時先暫停新工作，勿將 app-state 當成快取清理。異常中斷可能留下未發佈的 .partial 或未登錄的 ZIP。先停止寫入、備份並比對索引與檔名，未確認來源及權限前不得移除或交給其他帳號。

## 5. 備份、復原與驗收

1. PostgreSQL 設 Coolify Scheduled Backup 或用 PostgreSQL 18 工具執行 `pg_dump -Fc`。建議每日一次，保留 14 份日備份和 8 份週備份，加密送至異地 S3。可用 `--exclude-table-data=public.bv_sessions` 避免復原舊登入。資料卷本身不能取代備份。
2. 每日及升級前先暫停新工作和刪除、等現有工作完成，再配對備份 PostgreSQL（含 bv_error_log）及 `app-state` 的統計檔與 `batch-results/*.zip`，記錄校驗碼、工作識別碼及統計值，採相同異地保存週期。已刪除檔案可能仍存在較早備份，直到保留期結束。自訂不可重建音色或模型需另做加密備份。不要只備份在同一顆 SSD。
3. 先在隔離環境建**全新空白** PostgreSQL 18，使用專屬帳號及 `pg_restore --exit-on-error --no-owner --no-acl -d "$RESTORE_DATABASE_URL" backup.dump` 復原。若備份含登入資料，切換前在隔離還原庫將 `bv_sessions.expires_at` 設為過去時間，避免舊 Cookie 恢復效力。比對帳號數、管理者與審核狀態。禁止以正式庫作為演練目標。
4. 還原同時間點的統計和 ZIP 到新的 app-state，確認 UID/GID 10001、雜湊、索引擁有者、檔案數和大小，核對備份後已刪除項目並避免重新公開，設定新 Internal URL，重跑 migration，驗證健康檢查、登入、核准、批次內容及統計後才切換。回滾時保留新舊資料與備份，切回相容的映像及對應資料庫和卷，不對正式資料做破壞性降版。
5. 上線前以兩個一般帳號及管理者測試註冊、待審拒絕、核准、停用、登出和下載隔離。用已授權的短音檔與兩列 CSV 驗證首次下載、實際發音、WAV 數量、manifest、重啟後帳號、統計和重新下載的 ZIP 雜湊。再用測試檔驗證只有本人可手動刪除、確認後清單與檔案均移除。確認反向代理保留 Cookie、請求標頭與長度，並確認檔案上限和逾時。健康檢查成功無法證明模型可用。
