# Steward DS 第一期接口说明（v1）

本文固定第一期本地闭环使用的 DS 接口。设计背景见 [steward_ds.md](../steward_ds.md)。设计文档中的路径和 JSON 是示例；实现、适配和测试以本文为准。

第一期范围：本机 HTTP/JSON、两台机器人、一个房间、一条 `pick`、两个技能实现、一个训练智能体。第一期不做 gRPC 订阅、公有云发现、跨区域路由和完整控制台。

DS 默认关闭。只有显式执行 `steward ds` 或测试自行启动服务时才监听。`steward up`、基准和封闭评测默认不连接 DS。

## 公共约定

基址：`http://127.0.0.1:7430`。

每个业务请求携带：

- `X-Steward-Actor`：调用方身份。第一期本地身份为 `robot-a`、`robot-b`、`trainer`、`approver`、`outsider`。
- `X-Steward-Purpose`：用途，例如 `navigate`、`pick`、`train`、`approve`。
- 写请求另带 `Idempotency-Key`。同一身份、同一路径、同一键重复提交相同内容时返回原结果；内容不同返回 `409`。

成功响应为 JSON 对象，并包含 `requestId`。错误响应：

```json
{
  "requestId": "req-1",
  "error": {
    "code": "forbidden",
    "message": "actor cannot read shared maps",
    "retryable": false
  }
}
```

| HTTP | code | 含义 |
|---|---|---|
| 400 | `invalid_request` | 缺字段、时间格式错误或请求含禁止字段 |
| 401 | `unauthenticated` | 缺少或未知身份 |
| 403 | `forbidden` | 身份存在但用途或资源未授权 |
| 404 | `not_found` | 地点、会话、对象或发布不存在 |
| 409 | `conflict` | 幂等键冲突，或未批准实现被当作可部署版本 |
| 412 | `precondition_failed` | 版本前提不成立 |

机器人请求不得携带 `worldState`、`groundTruth`、`gtPose`、`egoState`。服务端拒绝这些字段，地图查询也不返回它们。空地图结果表示未知，不表示可通行。

时间使用带时区的 ISO-8601。`validAt` 是事实有效时刻，`knownAt` 是信息截止时刻。`recordedAt` 晚于 `knownAt` 的记录对这次查询不可见。

## 地图

### `POST /v1/maps/observations`

机器人提交允许共享的局部观测。服务端写入 `recordedAt`，并生成不可变记录。

请求：

```json
{
  "world": "sim",
  "placeId": "kitchen-1",
  "observedAt": "2027-01-01T09:03:00+08:00",
  "validFrom": "2027-01-01T09:03:00+08:00",
  "validTo": "2027-01-01T09:20:00+08:00",
  "frame": "kitchen-local",
  "geometry": {
    "kind": "obstacle",
    "label": "cart",
    "boundsM": {"min": [1.2, 0.4, 0.0], "max": [1.8, 1.0, 0.9]}
  },
  "uncertaintyM": 0.05,
  "visibility": "shared",
  "deviceObservationId": "a-cart-1"
}
```

`visibility` 第一期只接受 `shared`。同一身份重复提交同一 `deviceObservationId` 返回原记录。

成功：`200`，返回 `observationId`、`placeId`、`recordedAt`、`version`。

### `POST /v1/maps/query`

请求：

```json
{
  "world": "sim",
  "place": {"placeId": "kitchen-1"},
  "validAt": "2027-01-01T09:05:00+08:00",
  "knownAt": "2027-01-01T09:05:00+08:00",
  "purpose": "navigate",
  "character": {"widthM": 0.52, "turnRadiusM": 0.44}
}
```

`place` 也可使用 `building`、`floor`、`room` 别名。第一期房间别名解析到 `kitchen-1`。

成功：`200`。

```json
{
  "requestId": "req-2",
  "placeId": "kitchen-1",
  "snapshotVersion": 1,
  "indexCutoff": "2027-01-01T09:05:00+08:00",
  "records": [],
  "unknown": true
}
```

`records` 只包含该身份在该用途下获准看到的共享观测。`unknown: true` 表示当前条件下没有可用记录。

## 对象

### `GET /v1/objects/{id}`

返回对象字节。清单对象使用 JSON；技能包使用 `application/octet-stream`。未授权返回 `403`。技能包在发布批准前，机器人不能下载。

## 技能目录

### `POST /v1/isa/resolve`

请求：

```json
{
  "robotModel": "steward-bot",
  "system1Role": "manipulation",
  "instruction": "pick",
  "sceneTags": ["transparent-cup"],
  "deviceProfile": "single-arm-v2"
}
```

只返回已批准且与本体、职责、指令匹配的实现。没有合格实现时 `candidates` 为空数组，并给出 `reason`。解析成功不表示已下载或已激活。

### `POST /v1/releases`

训练智能体提交候选实现。成功受理返回 `202`。批准前，`resolve` 不能返回该实现。

### `POST /v1/releases/{id}/approve`

批准者将候选标为已批准。第一期本地闭环用这一操作代替完整的车队 rollout。

## 对话

### `POST /v1/conversations`

创建私聊或任务群。加入会话不自动获得地图、附件或模型读取权。

### `POST /v1/conversations/{id}/messages`

发送问题、答复或结果。服务端保存成功只表示已送达会话，不表示对方已认领。

### `GET /v1/conversations/{id}/messages?after={cursor}`

按游标补读仍有权查看的消息。退群或非成员返回 `403`。

### `POST /v1/conversations/{id}/claims`

认领一条求助消息。同一消息只能被一人认领。

## 本地启动

```sh
steward ds --host 127.0.0.1 --port 7430 --data-dir var/ds
```

数据目录保存对象字节。进程退出后，未加持久目录时内存状态丢弃。测试使用临时目录和动态端口。
