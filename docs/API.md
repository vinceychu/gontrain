# Gontrain HTTP API

`gontrain serve --port 8642 --net nets/b6c64.gtnn [--bind 127.0.0.1] [--visits 200] [--threads 1]`

JSON over HTTP/1.1. Coordinates are GTP vertices: columns skip `I`, row 1 is the bottom, `pass` is a pass. The board string is `N*N` characters, row-major from the top left, `X` black, `O` white, `.` empty.

Every response includes:

```
Access-Control-Allow-Origin: *
Access-Control-Allow-Methods: GET, POST, OPTIONS
Access-Control-Allow-Headers: Content-Type
```

`OPTIONS` on any path is a CORS preflight and returns `204` with an empty body.

`--evaluator uniform` is accepted in place of `--net` for tests. Games are kept in memory (LRU, 128 by default).

## `GET /api/health`

```bash
curl -s http://127.0.0.1:8642/api/health
```

```json
{"name":"Gontrain","version":"0.1.0","net":"b6c64","sizes":[2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19]}
```

## `POST /api/new`

```bash
curl -s http://127.0.0.1:8642/api/new \
  -H 'content-type: application/json' \
  -d '{"size":9,"komi":7.5,"handicap":0,"rules":"chinese"}'
```

```json
{"id":"g1","size":9,"komi":7.5,"to_move":"B","board":".................................................................................","moves":[],"game_over":false}
```

`handicap` is a fixed handicap of 2..=9 (black stones, white to move). `rules` must be omitted or `"chinese"`.

## `POST /api/play`

```bash
curl -s http://127.0.0.1:8642/api/play \
  -H 'content-type: application/json' \
  -d '{"id":"g1","move":"D4","color":"B"}'
```

Success returns the same state object as `/api/new`. `color` is optional (`B`/`W`/`black`/`white`); when set it must be the side to move.

Illegal moves are HTTP 400:

```json
{"error":"illegal move","reason":"occupied"}
```

`reason` is one of `occupied`, `ko`, `superko`, `suicide`, `offboard`, `gameover`, `color`.

## `POST /api/genmove`

```bash
curl -s http://127.0.0.1:8642/api/genmove \
  -H 'content-type: application/json' \
  -d '{"id":"g1","visits":200,"play":true}'
```

```json
{
  "move": "Q5",
  "winrate": 0.51,
  "scoreLead": 0.4,
  "top": [
    {"move":"Q5","visits":80,"winrate":0.51,"scoreLead":0.4,"prior":0.12,"pv":["Q5","D4"]}
  ],
  "state": {"id":"g1","size":9,"komi":7.5,"to_move":"B","board":"...","moves":["D4","Q5"],"game_over":false}
}
```

`play` defaults to `true`. `false` reports the move and leaves the board unchanged. `winrate` and `scoreLead` are from the side that was to move. `visits` overrides the server default.

## `POST /api/analyze`

By id:

```bash
curl -s http://127.0.0.1:8642/api/analyze \
  -H 'content-type: application/json' \
  -d '{"id":"g1","visits":200}'
```

Or from a move list (no stored game):

```bash
curl -s http://127.0.0.1:8642/api/analyze \
  -H 'content-type: application/json' \
  -d '{"size":9,"komi":7.5,"moves":["D4","C6"],"visits":50}'
```

```json
{
  "winrate": 0.48,
  "scoreLead": -0.3,
  "top": [
    {"move":"E5","visits":20,"winrate":0.52,"scoreLead":0.1,"prior":0.08,"pv":["E5","D5"]}
  ],
  "ownership": [0.0, 0.1]
}
```

`ownership` has length `N*N`, side to move, about `+1` own and `-1` opponent.

## `POST /api/undo`

```bash
curl -s http://127.0.0.1:8642/api/undo \
  -H 'content-type: application/json' \
  -d '{"id":"g1"}'
```

Returns the state. Handicap stones are not undone. HTTP 400 `{"error":"cannot undo"}` when the move list is empty.

## `GET /api/state?id=g1`

```bash
curl -s 'http://127.0.0.1:8642/api/state?id=g1'
```

Returns the state object. Unknown ids are HTTP 404 `{"error":"unknown game"}`.
