# GitHub Token 是什么、怎么申请

## 这是什么

Token 是一串以你的身份调用 GitHub API 的凭证，**不是密码**，可以单独撤销、单独设有效期。它只用于提高 API 调用额度，不登录、不代表账号密码。

- 没有 Token（匿名）：搜索接口约 **10 次/分钟**，核心接口约 **60 次/小时**。
- 有 Token：搜索接口约 **30 次/分钟**，核心接口约 **5000 次/小时**。
- 具体数值以 GitHub 官方文档/响应头为准；本项目只读取公开仓库，v0 没有 Token 也能跑，只是慢。

## 申请步骤（Fine-grained token）

1. 登录 github.com，右上角头像 → **Settings**。
2. 左侧最下方 **Developer settings**。
3. **Personal access tokens** → **Fine-grained tokens** → **Generate new token**。
4. 填写：
   - Token name：`github-search-local`
   - Expiration：90 days（或自定义）
   - Repository access：**Public repositories (read-only)** —— 本项目只需要公开数据。
   - 权限保持默认（公开仓库的 Metadata 只读即可），**不需要**勾选任何写权限。
5. 生成后**立即复制**（只显示一次）。

## 放在哪里

1. 在项目根目录新建 `.env` 文件（已加入 `.gitignore`，不会进版本库）。
2. 写一行：

```text
GITHUB_TOKEN=粘贴你的token
```

3. **不要把 Token 发到聊天里**，也不要提交到 Git。程序只从环境变量 / `.env` 读取。

## 撤销

Settings → Developer settings → Personal access tokens 里对应条目的 Revoke / Delete，随时可撤。
