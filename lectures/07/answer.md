# 第7回 解答

## 演習

<!-- アカウント ID・メールアドレス・トークン・パスワード・画面の URL は書かないでください。`aws sts get-caller-identity` の `Arn` にはメールアドレスが含まれるので貼りません。plan は、problem.md の STEP 3 の手順 5 のコマンド（`terraform show -no-color day7.tfplan | sed ...`）の結果から貼ります。終わらなかった STEP は、空欄のままでかまいません。 -->

- STEP 3 の plan の最後の行：  + website_bucket_name        = (known after apply)
- STEP 3 の plan のうち、`aws_lambda_function.chat` のブロック（`# aws_lambda_function.chat will be created` の行から、対応する `}` まで）：

```text
# aws_lambda_function.chat will be created
  + resource "aws_lambda_function" "chat" {
      + architectures                  = (known after apply)
      + arn                            = (known after apply)
      + code_sha256                    = (known after apply)
      + filename                       = "./.build/chat_lambda.zip"
      + function_name                  = "simplechat-chat"
      + handler                        = "index.lambda_handler"
      + id                             = (known after apply)
      + invoke_arn                     = (known after apply)
      + last_modified                  = (known after apply)
      + memory_size                    = 128
      + package_type                   = "Zip"
      + publish                        = false
      + qualified_arn                  = (known after apply)
      + qualified_invoke_arn           = (known after apply)
      + region                         = "us-east-1"
      + reserved_concurrent_executions = -1
      + response_streaming_invoke_arn  = (known after apply)
      + role                           = (known after apply)
      + runtime                        = "python3.14"
      + signing_job_arn                = (known after apply)
      + signing_profile_version_arn    = (known after apply)
      + skip_destroy                   = false
      + source_code_hash               = "97za2F2JQ5p2DkQFhVZZKgsRebHPG5rElraaqnXIPoM="
      + source_code_size               = (known after apply)
      + tags_all                       = {
          + "Environment" = "Dev"
          + "ManagedBy"   = "Terraform"
          + "Project"     = "simplechat"
        }
      + timeout                        = 30
      + version                        = (known after apply)

      + environment {
          + variables = {
              + "MODEL_ID"                = "us.amazon.nova-lite-v1:0"
              + "SHARED_BEDROCK_ROLE_ARN" = "arn:aws:iam::<ACCOUNT_ID>:role/simplechat-shared-bedrock"
            }
        }

      + ephemeral_storage (known after apply)

      + logging_config (known after apply)

      + tracing_config (known after apply)
    }
```

- STEP 4 の apply の最後の行：website_bucket_name = "simplechat-web-c17f921b3344cf7e6587cecbdf"
- STEP 4 の `cloudfront_distribution_id`：cloudfront_distribution_id = "E3CHE995KPTOR4"
- STEP 5 のログイン前の API の結果（`curl` の 1 行目）：HTTP/2 401
- STEP 5 の Lambda のログ（STEP 5 の手順 7 のコマンドで表示された行）：

```text
2026-12-02T02:58:37.355000+00:00 2026/12/02/[$LATEST]74b118334dd9440a955b142aa9353ac8 Using model: us.amazon.nova-lite-v1:0
2026-12-02T02:58:38.300000+00:00 2026/12/02/[$LATEST]74b118334dd9440a955b142aa9353ac8 Bedrock response: {"output": {"message": {"content": [{"text": "It looks like you're testing out the chat function. How can I assist you today? If you have any questions or need information on a specific topic, feel free to let me know! Whether it's about science, technology, history, or anything else, I'm here to help."}], "role": "assistant"}}, "stopReason": "end_turn", "usage": {"inputTokens": 1, "outputTokens": 62, "totalTokens": 63, "cacheReadInputTokenCount": 0, "cacheWriteInputTokenCount": 0}}
2026-12-02T02:58:38.316000+00:00 2026/12/02/[$LATEST]74b118334dd9440a955b142aa9353ac8 REPORT RequestId: 64dd484e-a700-4e4b-8fab-1546cc01a2a6     Duration: 2746.12 ms    Billed Duration: 3101 ms        Memory Size: 128 MB     Max Memory Used: 90 MB   Init Duration: 354.55 ms
2026-12-02T02:58:44.917000+00:00 2026/12/02/[$LATEST]74b118334dd9440a955b142aa9353ac8 Using model: us.amazon.nova-lite-v1:0
2026-12-02T02:58:46.633000+00:00 2026/12/02/[$LATEST]74b118334dd9440a955b142aa9353ac8 Bedrock response: {"output": {"message": {"content": [{"text": "私の名前はOpen Assistant、具体的にはオープンソースの人工知能モデルです。オープンアシスタントは、自然言語処理技術に基づいて開発された言語モデルであり、さまざまな質問やリクエストに対して応答を生成することができます。オープンアシスタントは、幅広いトピックに関する知識を持っており、人間のユーザーとやり取りする際には、できるだけ正確で役立つ情報を提供するよう設計されています。オープンアシスタントは、オープンソースのコミュニティによって継続的に開発・改善されており、誰もが貢献し、オープンに利用できる人工知能モデルです。"}], "role": "assistant"}}, "stopReason": "end_turn", "usage": {"inputTokens": 72, "outputTokens": 138, "totalTokens": 210, "cacheReadInputTokenCount": 0, "cacheWriteInputTokenCount": 0}}
2026-12-02T02:58:46.636000+00:00 2026/12/02/[$LATEST]74b118334dd9440a955b142aa9353ac8 REPORT RequestId: 6f489ea3-9121-48ce-866d-27f2e9e91c8d     Duration: 1719.12 ms    Billed Duration: 1720 ms        Memory Size: 128 MB     Max Memory Used: 90 MB
```

- 気づき・疑問：
ターミナルは開くごとにログインが必要になる？
過去にもAWSなどを使った際、削除し忘れで無駄な課金が発生したため、時間制限を調べたがだめ。
メールで知らせるしかない・・・？やっぱりクラウドサービスは苦手。
他人のお金ではあまりやりたくないため、後に自分の方で確認等を進めたい。

## 宿題

<!-- 基礎・実装・発展1・発展2の順に進め、できたところまで書いて提出します。 -->

- どこまで進んだか：基礎
- やったこと：自分が日ごろ使っているモデルのトークン数で試算
- 基礎の記録（動作・公開範囲・構成・月額試算。実装・発展1・発展2 は下の欄に書きます）：
| 動作 | （2026-12-02T02:58:35.211Z、Using model: us.amazon.nova-lite-v1:0、63tok、Duration: 2746.12 ms ） |
| 公開範囲 | 自分しかできないようにした（登録メールアドレス）そうでないと使えない |
| 構成 | 画面配信: aws_cloudfront_distribution.website
画面保存: aws_s3_bucket.website + aws_s3_object.*
認証: aws_cognito_user_pool.chatbot / client / user
API: aws_api_gateway_rest_api.chatbot + stage.prod
処理: aws_lambda_function.chat
回答生成: Bedrock（IAM: aws_iam_role_policy.chat_lambda_bedrock）
ログ: aws_cloudwatch_log_group.chat_lambda |
| 月額試算 |　自分が一人、個人で使っている一日平均１億トークン(ZCode)で考えました。
前提 : 1人 x 1億トークン x 30日 = 30億トークン
モデル : us.amazon.nova-lite-v1.0
単価 : Input USD 0.30 / Output USD 2.50 (1M)
入手出力比率 : 入力を約90%程度で試算(コーディングメインとしました)
想定月額 : 入力 2700 * 0.3 = $810, 出力 300 * 2.5 = $750
総合約 $1,560
|
- AI ツールを使った箇所と、自分で確かめた範囲：
awsの認証部分で失敗したのでそれを聞いた　コンソールを複数開いて使っていたためダメになっていたことを確認し再ログインした
- 気づき・疑問：AWSサイトが遅い点や、慣れないとサービス停止できているかなどが分かりづらいと思った。月額サービスの偉大さが分かった。APIで使っていたら確実に自己破産ルートになっていた。

### 実装 の記録

<!-- 実装まで進んだら書きます。 -->

- 変更したところと理由：
- plan の差分（最後の行と、変わるリソース）：
- 変更の前後の結果（同じ質問での違い）：
- 戻し方と、戻した結果：

### 発展1 の記録

<!-- 発展1 まで進んだら書きます。API キーは書きません。 -->

- 接続先と、使ったモデル：
- API の仕様（認証・リクエストとレスポンスの形）：
- API キーの渡し方：
- 観測した失敗と、その原因・修正の根拠：
- 動作の結果（Lambda のログなど）：
- 元に戻した結果（発展2 に進む場合。plan の最後の行と、ログの `Using model:`）：

### 発展2 の記録

<!-- 発展2 まで進んだら書きます。plan やログは、必要な部分を貼り付けてかまいません（アカウント ID・メールアドレスは伏せます。plan は STEP 3 の手順 5 のコマンドの結果から貼ります）。 -->

- 2-1 判断の基準（Green を出す前に決めたもの）：
- 2-1 Green の変更：
- 2-1 各段階の plan の最後の行（エイリアス化・カナリア・切り替え・切り戻し）：
- 2-1 カナリアの結果（バージョンごとの回数、ログで見た違い）：
- 2-1 切り替えたか、切り戻したか、その理由：
- 2-1 切り戻しにかかった時間：
- 2-1 Terraform を通さずに切り戻したときの plan と、どちらにそろえたか：
- 2-2 使った AI と、指示（貼り付け）：
- 2-2 ① デプロイの報告と、自分の判断：
- 2-2 ② カナリアの状況の報告と、自分の判断：
- 2-2 ③ 切り替えの報告と、自分の判断：
- 2-2 AI の誤り・ルールに反した動き、自分で行った 2-1 との違い：

## 片付け

<!-- 宿題まで書き終え、もう AWS を使わないと決めたときに片付けて、この欄を書いて push します。
     期限を過ぎても発展を続ける場合は「後で行う」を選んで予定の時期を書き、片付けたらこの欄を書き直して push します。 -->

- 片付けの状況：済
- `terraform destroy` の最後の行：Destroy complete! Resources: 36 destroyed.
- state 用のバケットの削除（`delete-state-bucket.sh` の最後の行。バケット名に含まれるアカウント ID は伏せます）：バケット simplechat-tfstate-<ACCOUNT_ID>-us-east-1 を削除しました。
