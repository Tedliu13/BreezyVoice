# AGENTS.md — Coolify 專案開發與部署規範

本檔適用於部署至 NCDRCC 共用 Coolify 平台的所有專案。Codex 在分析、修改、測試或準備部署本 Repository 時，必須遵守以下規則。若專案既有需求與本規範衝突，先停止並列出衝突，不得自行放寬安全或資料保存要求。

## 1. 目標環境

- 正式平台：自架 Coolify。
- 正式網域：`https://<project-slug>.apps.ncdrcc.com`。
- 公開流量：由 Coolify Traefik 經 TCP 80/443 處理。
- Docker Root Dir：`/data/docker`，位於 14 TB SSD。
- Coolify資料：`/data/coolify`，位於 14 TB SSD。
- 應用程式不得自行安裝或取代主機上的 Nginx、Traefik、Docker、Coolify或防火牆設定。

## 2. 權限與部署邊界

- Codex可以修改 Repository 內的程式碼、Dockerfile、Compose、測試及說明文件。
- Codex不得直接登入正式 VM、修改正式主機設定、執行正式部署，或在正式 VM 執行 `docker compose up`。
- 正式部署必須由 GitHub push/webhook 觸發 Coolify，或由獲授權管理者在 Coolify介面操作。

## 3. Repository 基本要求

依專案型態提供下列必要檔案：

- `Dockerfile`：production-ready，使用固定且受支援的基底映像版本。
- `docker-compose.yaml`。
- `.dockerignore`、`.gitignore`。
- `.env.example`：只列變數名稱與非敏感範例。
- `README.md`。
- `COOLIFY_DEPLOYMENT.md`：列出部署方式、內部 port、環境變數、storage、migration、health check、備份與復原。

不得提交：

- `.env`、正式 `DATABASE_URL`、密碼、API key、token。
- `*.pem`、`*.key`、service account 或其他 credentials。
- PostgreSQL/Redis資料目錄、使用者上傳資料、大型 datasets、備份檔及 build artifacts。

## 4. 應用程式網路規則

- Web process 必須監聽 `0.0.0.0`，不可只監聽 `127.0.0.1`。
- 清楚記錄 container 內部服務 port。
- HTTP服務優先使用 `expose`，由 Coolify Proxy 對外提供網域與 HTTPS。
- 除非管理者核准，不得加入 host port mapping，例如 `8000:8000`。
- PostgreSQL `5432`、Redis `6379` 等資料服務不得公開到 Host 或 Internet。
- Application 應透過 Coolify Internal URL／container hostname 連線；不得以 `localhost`、`127.0.0.1` 或 VM 公網 IP 連線到另一個 container。

## 5. PostgreSQL 標準

- 全新正式專案預設使用由 Coolify建立的獨立 PostgreSQL 18 Resource。
- Production Compose 原則上不再建立 PostgreSQL container，而是讀取 `DATABASE_URL`。
- PostgreSQL 18 的 persistent data path 是 `/var/lib/postgresql`，不是舊版常見的 `/var/lib/postgresql/data`。
- 若專案必須在 Compose 中使用 PostgreSQL，固定 major version，例如 `postgres:18-alpine`；禁止 `postgres:latest`。
- 既有 PostgreSQL 16/17 專案不得直接更換 image tag 或沿用舊 data volume 升級；必須先備份並採用 `pg_dump/restore`、`pg_upgrade` 或核准的升級程序。
- Repository 必須提供可重複、安全執行的 migration 指令；不得在啟動時自動 drop 正式資料表。
- 若使用 PostGIS、pgvector 或其他 extensions，必須記錄版本需求並驗證 PostgreSQL 18 相容性。

## 6. 儲存規範

### 6.1 Named volumes

- 一般應用資料、資料庫資料及小型持久資料優先使用 Docker named volumes。
- 主機 Docker Root 已是 `/data/docker`，所以 named volumes 會自動存放於 14 TB SSD。
- Compose 不得直接指定 `/data/docker/volumes/...`；該路徑由 Docker管理。

### 6.2 Bind mounts

只有大型 datasets、使用者上傳、產製成果、跨服務共用資料或必須由主機直接管理的檔案，才可使用 bind mount。

允許的主機來源路徑：

- `/data/app-data/<project-slug>/...`
- `/data/datasets/<project-slug>/...`
- `/data/backups/<project-slug>/...`
- 經管理者核准的 `/data/datasets/shared/...`

禁止將正式持久資料 bind mount 到：

- `/home`、`/opt`、`/var`、`/root`、`/tmp`。
- Repository checkout、未核准的相對路徑或系統碟其他位置。

其他要求：

- 共用 datasets 預設以 `:ro` 唯讀掛載。
- 只有明確負責更新資料的 service 可以取得寫入權限。
- 不得使用 `chmod 777`；先確認 container UID/GID，再提出最小必要權限。
- 修改既有 volume 或 mount 前，先盤點資料、備份並提出遷移方式；不得假設更換 mount 會自動搬移資料。

## 7. Compose 規則

- 使用 Compose specification 支援的標準語法。
- 每個 service 使用清楚且穩定的名稱。
- 加入適當的 health check、restart policy 與 log rotation。
- 使用環境變數引用 secrets，不得把 secret 寫入 image layer、Dockerfile、Compose 或 Git。
- Persistent volumes 必須在頂層 `volumes:` 明確宣告。
- 修改 Compose 後至少執行 `docker compose config`。
- 若使用 Coolify Docker Compose Resource，volume 設定以 Repository 裡的 Compose 為準；不得假設可在 Coolify Persistent Storage 畫面直接覆寫。
- 不得加入 `privileged: true`、`network_mode: host`、`/var/run/docker.sock` 或廣泛的 host filesystem mounts，除非管理者明確核准。

## 8. 資源與穩定性

- 提供 CPU、RAM 與 storage 成長量建議，不得假設共用 VM 資源無上限。
- Worker、同步及大量資料處理服務應設定合理 concurrency，避免耗盡主機資源。
- Log 必須輪替，不得無限制寫入。
- Cache 與不可重建資料必須分開，並在文件中說明可否安全刪除。
- 刪除 container、volume、database、mount 或正式資料屬破壞性操作；沒有使用者明確授權不得執行。

## 9. 備份與復原

- Persistent volume 不是備份。
- PostgreSQL 必須使用 database-aware backup，例如 Coolify Scheduled Backup／`pg_dump`，並設定保留週期。
- 重要檔案 storage 必須記錄備份範圍、頻率、保存位置與復原程序。
- 正式上線前應至少驗證一次備份與還原流程。
- 本機同碟備份只能處理誤刪，不能取代 S3 或其他異地備份。

## 10. Codex 工作流程

執行任何修改前：

1. 讀取本檔及 Repository 內較深層的 `AGENTS.md`。
2. 盤點架構、services、ports、環境變數、資料庫、write paths、volumes、migration 與備份需求。
3. 說明預計修改與風險；發現既有正式資料時不得假設可重建。

修改後：

1. 執行與變更相關的單元測試、build及 Compose驗證。
2. 稽核所有 mounts，列出 `type/source/destination/read-only`。
3. 確認沒有 secret、公開資料庫 port、系統碟持久路徑或危險 Docker權限。
4. 更新 `.env.example`、README及 `COOLIFY_DEPLOYMENT.md`。
5. 提供變更摘要、測試結果、尚未驗證事項，以及管理者需在 Coolify手動設定的項目。
6. 不得聲稱已完成正式部署，除非獲得明確授權且確實驗證。

## 11. 部署前必要交付清單

Codex 最終回報至少包含：

- 部署類型：Dockerfile／Docker Compose。
- Build command、start command及內部 port。
- 必要與選用環境變數；敏感值只列名稱。
- PostgreSQL版本、extensions、migration與 Internal URL 變數名稱。
- 每個 persistent volume/bind mount 的用途與容器路徑。
- 建議的正式網域。
- Health check、資源限制與 log設定。
- 備份及復原步驟。
- 已執行的測試與結果。
- 需要 Coolify管理者核准或操作的事項。

