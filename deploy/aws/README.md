# Deploying to AWS, step by step

The target: one small EC2 instance runs the same `docker compose` stack as your laptop (API + Postgres with
pgvector). GitHub Actions builds the image, pushes it to Amazon ECR, and tells the instance to pull and restart it
through AWS Systems Manager (SSM). Nobody stores AWS access keys: GitHub logs in with OIDC, and the instance uses
an IAM role.

```
git push main ─▶ ci.yml (lint, tests, retrieval gate, docker build)
                    │ success
                    ▼
               deploy.yml ── OIDC ──▶ IAM role "status-assistant-deploy"
                    │ docker push                │ ssm:SendCommand
                    ▼                            ▼
                 Amazon ECR  ◀── docker pull ── EC2 (role "status-assistant-ec2")
                                                 │ awslogs            │ s3:GetObject
                                                 ▼                    ▼
                                        CloudWatch Logs + alarm   S3 FAQ bucket
```

Everything below uses the AWS CLI v2. Replace the placeholders `ACCOUNT_ID`, `REGION` (e.g. `me-central-1`, the UAE
region), `FAQ_BUCKET`, `INSTANCE_ID` and `GITHUB_OWNER`, also inside the JSON files in `policies/`.

```bash
export REGION=me-central-1
export ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
```

Cost: a `t3.small` instance with a 20 GB disk is about USD 15-20 a month; ECR, S3, SSM and a few CloudWatch logs
cost cents at this size. Stop the instance when you do not need it.

## 1. Account safety first (before anything else)

1. Sign in as root once, turn on **MFA for the root user**, and do not use root again.
2. Create an admin identity for daily work: **IAM Identity Center** user (preferred) or an IAM user with MFA.
   Configure the CLI with it (`aws configure sso`).
3. Create a **budget alarm** at USD 10, so a mistake costs at most a coffee:

```bash
aws budgets create-budget --account-id "$ACCOUNT_ID" \
  --budget '{"BudgetName":"monthly-10","BudgetLimit":{"Amount":"10","Unit":"USD"},"TimeUnit":"MONTHLY","BudgetType":"COST"}' \
  --notifications-with-subscribers '[{"Notification":{"NotificationType":"ACTUAL","ComparisonOperator":"GREATER_THAN","Threshold":80,"ThresholdType":"PERCENTAGE"},"Subscribers":[{"SubscriptionType":"EMAIL","Address":"you@example.com"}]}]'
```

## 2. ECR repository (where the images live)

```bash
aws ecr create-repository --region "$REGION" --repository-name status-assistant \
  --image-scanning-configuration scanOnPush=true
# keep only the last 10 images
aws ecr put-lifecycle-policy --region "$REGION" --repository-name status-assistant --lifecycle-policy-text \
  '{"rules":[{"rulePriority":1,"selection":{"tagStatus":"any","countType":"imageCountMoreThan","countNumber":10},"action":{"type":"expire"}}]}'
```

## 3. Private S3 bucket for the FAQ

```bash
aws s3api create-bucket --bucket FAQ_BUCKET --region "$REGION" \
  --create-bucket-configuration LocationConstraint="$REGION"
aws s3api put-public-access-block --bucket FAQ_BUCKET --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
aws s3api put-bucket-encryption --bucket FAQ_BUCKET --server-side-encryption-configuration \
  '{"Rules":[{"ApplyServerSideEncryptionByDefault":{"SSEAlgorithm":"AES256"}}]}'
aws s3 cp data/faq.json s3://FAQ_BUCKET/faq.json
```

The app reads it when `FAQ_SOURCE=s3://FAQ_BUCKET/faq.json` (see `src/app/seed.py`). To publish a new FAQ: upload
the file, then run `python -m app.seed --reset` in the container (an SSM command, like the deploy).

## 4. App settings in SSM Parameter Store

Secrets stay out of the repository and out of the image. The instance reads them at boot (`user-data.sh`).

```bash
p() { aws ssm put-parameter --region "$REGION" --name "/status-assistant/$1" --value "$2" --type "${3:-String}" --overwrite; }
p SESSION_SECRET "$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')" SecureString
p STAFF_API_KEY  "$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')" SecureString
p POSTGRES_PASSWORD "$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')" SecureString
p OPENAI_API_KEY "<your model provider key>" SecureString
p LLM_PROVIDER openai
p LLM_MODEL nvidia/nemotron-3.5-super-vl
p LLM_BASE_URL https://openrouter.ai/api/v1
p PRICE_INPUT_PER_MTOK 0.15
p PRICE_OUTPUT_PER_MTOK 0.45
p FAQ_SOURCE s3://FAQ_BUCKET/faq.json
```

## 5. IAM role for the EC2 instance (least privilege)

`policies/ec2-permissions.json` allows exactly: read `faq.json` from the FAQ bucket, write to one CloudWatch log
group, read the `/status-assistant` parameters, and pull the one ECR repository. The AWS managed policy
`AmazonSSMManagedInstanceCore` lets the SSM agent receive commands (that is how the deploy reaches the server).

```bash
aws iam create-role --role-name status-assistant-ec2 \
  --assume-role-policy-document file://deploy/aws/policies/ec2-trust-policy.json
aws iam put-role-policy --role-name status-assistant-ec2 --policy-name app \
  --policy-document file://deploy/aws/policies/ec2-permissions.json
aws iam attach-role-policy --role-name status-assistant-ec2 \
  --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
aws iam create-instance-profile --instance-profile-name status-assistant-ec2
aws iam add-role-to-instance-profile --instance-profile-name status-assistant-ec2 --role-name status-assistant-ec2
```

## 6. CloudWatch log group, metrics and an error alarm

The API writes one JSON line per conversation (`{"event": "chat", "steps": ..., "latency_ms": ..., ...}`, see
`src/app/main.py`). Metric filters turn those fields into metrics without any extra code.

```bash
aws logs create-log-group --region "$REGION" --log-group-name /status-assistant/api
aws logs put-retention-policy --region "$REGION" --log-group-name /status-assistant/api --retention-in-days 30

# metrics per conversation
for field in latency_ms steps input_tokens output_tokens cost_usd; do
  aws logs put-metric-filter --region "$REGION" --log-group-name /status-assistant/api \
    --filter-name "chat-$field" --filter-pattern '{ $.event = "chat" }' \
    --metric-transformations "metricName=$field,metricNamespace=StatusAssistant,metricValue=\$.$field"
done
aws logs put-metric-filter --region "$REGION" --log-group-name /status-assistant/api \
  --filter-name chat-handoffs --filter-pattern '{ $.event = "chat" && $.needs_human IS TRUE }' \
  --metric-transformations metricName=handoffs,metricNamespace=StatusAssistant,metricValue=1

# errors: tracebacks and failed model calls
aws logs put-metric-filter --region "$REGION" --log-group-name /status-assistant/api \
  --filter-name errors --filter-pattern '?Traceback ?ERROR ?"model call failed"' \
  --metric-transformations metricName=errors,metricNamespace=StatusAssistant,metricValue=1,defaultValue=0

aws sns create-topic --region "$REGION" --name status-assistant-alarms
aws sns subscribe --region "$REGION" --protocol email --notification-endpoint you@example.com \
  --topic-arn "arn:aws:sns:$REGION:$ACCOUNT_ID:status-assistant-alarms"
aws cloudwatch put-metric-alarm --region "$REGION" --alarm-name status-assistant-errors \
  --namespace StatusAssistant --metric-name errors --statistic Sum --period 300 --evaluation-periods 1 \
  --threshold 1 --comparison-operator GreaterThanOrEqualToThreshold --treat-missing-data notBreaching \
  --alarm-actions "arn:aws:sns:$REGION:$ACCOUNT_ID:status-assistant-alarms"
```

Then build a dashboard in the console (CloudWatch → Dashboards) with p50/p95 `latency_ms`, the sum of `handoffs`,
tokens, and `errors`, and put a screenshot in the main README.

## 7. The EC2 instance

```bash
AMI=$(aws ssm get-parameter --region "$REGION" \
  --name /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 --query Parameter.Value --output text)
SG=$(aws ec2 create-security-group --region "$REGION" --group-name status-assistant \
  --description "status-assistant API" --query GroupId --output text)
# No SSH rule: shell access goes through SSM Session Manager. Open the API port only to what serves HTTPS (step 9).
aws ec2 run-instances --region "$REGION" --image-id "$AMI" --instance-type t3.small \
  --iam-instance-profile Name=status-assistant-ec2 --security-group-ids "$SG" \
  --metadata-options HttpTokens=required \
  --block-device-mappings '[{"DeviceName":"/dev/xvda","Ebs":{"VolumeSize":20,"Encrypted":true}}]' \
  --user-data file://deploy/aws/user-data.sh \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=status-assistant}]' \
  --query 'Instances[0].InstanceId' --output text
```

`HttpTokens=required` turns on IMDSv2 (protects the instance role's credentials from SSRF). Check that the instance
appears in **Systems Manager → Fleet Manager** after a few minutes; if not, the role or the network is wrong.

## 8. GitHub OIDC role for the deploy workflow

```bash
# once per account: trust GitHub's token issuer
aws iam create-open-id-connect-provider --url https://token.actions.githubusercontent.com \
  --client-id-list sts.amazonaws.com

aws iam create-role --role-name status-assistant-deploy \
  --assume-role-policy-document file://deploy/aws/policies/github-oidc-trust-policy.json
aws iam put-role-policy --role-name status-assistant-deploy --policy-name deploy \
  --policy-document file://deploy/aws/policies/github-deploy-permissions.json
```

The trust policy only accepts tokens for `repo:GITHUB_OWNER/status-assistant:ref:refs/heads/main`: a fork, another
repository or another branch cannot assume the role. The permissions allow pushing to one ECR repository and running
`AWS-RunShellScript` on one instance.

In GitHub → Settings → Secrets and variables → Actions:

| Kind     | Name              | Value                                                    |
|----------|-------------------|----------------------------------------------------------|
| Secret   | `AWS_ROLE_ARN`    | `arn:aws:iam::ACCOUNT_ID:role/status-assistant-deploy`   |
| Secret   | `EC2_INSTANCE_ID` | the instance id from step 7                              |
| Variable | `AWS_REGION`      | `me-central-1` (the default if unset)                    |

Push to `main`. `ci.yml` runs; when it passes, `deploy.yml` builds, pushes and restarts the API. A failing test
means `ci` fails and the deploy job never starts.

## 9. HTTPS in front

Pick one:

- **Cloudflare Tunnel** (simplest, free): run `cloudflared` on the instance, point a hostname at
  `http://localhost:8000`. No inbound ports are open at all; change the compose port to `127.0.0.1:8000:8000`.
- **Application Load Balancer + ACM certificate**: a free certificate for your domain, an HTTPS listener on 443,
  a target group on port 8000 with health check `/healthz`. Allow port 8000 on the instance's security group only
  from the load balancer's security group. Costs about USD 18 a month.
- **Caddy on the instance**: a reverse proxy with automatic Let's Encrypt certificates; open 80/443 only.

## 10. Check it

```bash
curl https://your-domain/healthz                       # {"status":"ok"}
aws logs tail /status-assistant/api --region "$REGION" --follow
```

## Tear down

Terminate the instance, delete the ECR repository, the bucket, the log group, the alarm, the SNS topic, the two
roles and the parameters. The budget alarm can stay.
