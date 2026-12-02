// itch2lobster: Nasdaq TotalView-ITCH 5.0 -> LOBSTER-style message rows (+ optional top-N books).
//
// Fixed, task-owned converter for ai4fin-lob-message-generation. One pass over the day's raw ITCH
// stream (read from stdin, e.g. `pigz -dc day.gz | itch2lobster ...`). Prices are integers x10000 (ITCH
// native). Timestamps are int64 nanoseconds after midnight.
//
// Row mapping (LOBSTER event types):
//   A/F -> 1 (new limit order)
//   X   -> 2 (partial cancel; 3 if it removes the whole remainder)
//   D   -> 3 (delete; size = remaining shares)
//   U   -> 3 (delete old, size = remaining) + 1 (add new id, same side), same timestamp
//   E   -> 4 (execution of the named visible order, at its resting price)
//   C   -> printable: 4 on the named order (resting price; execution price kept in col 7)
//          non-printable: book removal, not a trade -> 2 (3 if it removes the remainder)
//   P   -> 5 (hidden execution). ITCH marks every P as 'B', so the side of the hidden
//          limit order is signed by price vs the displayed mid at that moment:
//          price > mid -> hidden SELL order hit (-1); price < mid -> hidden BUY order hit (+1);
//          price == mid (or no two-sided book) -> tick rule vs the previous trade price
//          (uptick -> -1, downtick -> +1, unchanged -> previous P sign, initially +1).
//          "Trade price" is the price column of the previous type-4/5 row (for C rows the
//          resting price), so signing depends only on information in the rows themselves.
//   Q   -> 6 (cross trade, size = shares, price = cross price, direction 0)
//   H   -> 7 (trading action; price -1 halt/pause, 0 quotation-only, 1 trading resumed)
//   B   -> counted, no row (broken trades never touch the book).
//
// Output per target symbol, in --out:
//   <SYM>.msg.npy   int64 [n, 8]: time_ns, type, order_id, size, price, direction, src, aux
//                   src = ITCH message letter (ord), aux = execution price for C rows,
//                   cross type (ord) for Q rows, else 0.
//   <SYM>.book<N>.npy int64 [n, 4N] (if --levels N > 0): state AFTER each row, LOBSTER column
//                   order ask_p1, ask_s1, bid_p1, bid_s1, ...; empty level = (9999999999,0) for
//                   asks and (-9999999999,0) for bids (LOBSTER dummy values).
//   meta.json       per-symbol stock directory (R), trading actions, counts, anomalies.
// Optionally --filtered-dir DIR: the same, one DIR/<SYM>.itch.gz per symbol.
// Optionally --filtered-itch <path.gz>: raw ITCH messages (with length prefix) of every system
//   event and every message whose stock locate belongs to a target symbol. Used only to feed the
//   independent reference reconstructions (MeatPy) in the acceptance check.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>
#include <zlib.h>

static inline uint16_t be16(const unsigned char* p) { return (uint16_t(p[0]) << 8) | p[1]; }
static inline uint32_t be32(const unsigned char* p) {
  return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3];
}
static inline uint64_t be48(const unsigned char* p) {
  uint64_t v = 0;
  for (int i = 0; i < 6; i++) v = (v << 8) | p[i];
  return v;
}
static inline uint64_t be64(const unsigned char* p) {
  uint64_t v = 0;
  for (int i = 0; i < 8; i++) v = (v << 8) | p[i];
  return v;
}

static const int64_t ASK_DUMMY = 9999999999LL;
static const int64_t BID_DUMMY = -9999999999LL;

struct Order {
  int32_t sym;
  int8_t side;  // +1 buy, -1 sell
  int64_t price;
  int64_t shares;
};

struct Sym {
  std::string name;
  int locate = -1;
  std::map<int64_t, int64_t> bids;  // price -> aggregate visible shares
  std::map<int64_t, int64_t> asks;
  FILE* frows = nullptr;   // streamed .npy bodies (header patched at the end)
  gzFile fitch = nullptr;  // per-symbol filtered raw ITCH (--filtered-dir)
  FILE* fbook = nullptr;
  size_t nrows = 0;
  std::vector<int64_t> bookbuf;
  int64_t last_trade_px = 0;
  int last_p_sign = 1;
  // stock directory
  std::string market_cat, fin_status, issue_class, issue_sub, auth, ssti, ipo, luld, etp, inv;
  int64_t round_lot = -1, etp_lev = 0;
  int round_lots_only = 0;
  std::vector<std::string> actions;
  std::map<char, int64_t> counts;
  int64_t anomalies = 0;
  std::vector<std::string> anomaly_examples;
};

static std::vector<Sym> syms;
static std::unordered_map<int, int> locate2sym;
static std::unordered_map<std::string, int> name2sym;
static std::unordered_map<uint64_t, Order> orders;
static int levels = 10;
static std::map<char, int64_t> global_counts;
static int64_t n_msgs = 0;

static void anomaly(Sym& s, const std::string& what) {
  s.anomalies++;
  if (s.anomaly_examples.size() < 20) s.anomaly_examples.push_back(what);
}

static void book_add(Sym& s, int side, int64_t px, int64_t sh) {
  auto& m = side > 0 ? s.bids : s.asks;
  m[px] += sh;
}
static void book_sub(Sym& s, int side, int64_t px, int64_t sh) {
  auto& m = side > 0 ? s.bids : s.asks;
  auto it = m.find(px);
  if (it == m.end()) { anomaly(s, "book_sub on missing level"); return; }
  it->second -= sh;
  if (it->second < 0) anomaly(s, "negative level");
  if (it->second <= 0) m.erase(it);
}

static void emit(Sym& s, int64_t t, int64_t type, int64_t id, int64_t size, int64_t px, int64_t dir,
                 char src, int64_t aux) {
  int64_t r[8] = {t, type, id, size, px, dir, (int64_t)(unsigned char)src, aux};
  fwrite(r, sizeof(int64_t), 8, s.frows);
  s.nrows++;
  if (levels > 0) {
    auto& b = s.bookbuf;
    b.clear();
    auto ai = s.asks.begin();
    auto bi = s.bids.rbegin();
    for (int l = 0; l < levels; l++) {
      if (ai != s.asks.end()) { b.push_back(ai->first); b.push_back(ai->second); ++ai; }
      else { b.push_back(ASK_DUMMY); b.push_back(0); }
      if (bi != s.bids.rend()) { b.push_back(bi->first); b.push_back(bi->second); ++bi; }
      else { b.push_back(BID_DUMMY); b.push_back(0); }
    }
    fwrite(b.data(), sizeof(int64_t), b.size(), s.fbook);
  }
}

static std::string trim8(const unsigned char* p) {
  std::string s((const char*)p, 8);
  while (!s.empty() && s.back() == ' ') s.pop_back();
  return s;
}

// .npy v1 header padded to a fixed 128 bytes so the body can be streamed and the shape patched.
static void write_npy_header(FILE* f, size_t nrows, size_t ncols) {
  char hdr[256];
  int n = snprintf(hdr, sizeof hdr, "{'descr': '<i8', 'fortran_order': False, 'shape': (%zu, %zu), }", nrows, ncols);
  std::string h(hdr, n);
  h.append(128 - 10 - 1 - h.size(), ' ');
  h.push_back('\n');
  unsigned char magic[10] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, 0, 0};
  uint16_t hl = (uint16_t)h.size();
  magic[8] = hl & 0xff; magic[9] = hl >> 8;
  fseek(f, 0, SEEK_SET);
  fwrite(magic, 1, 10, f);
  fwrite(h.data(), 1, h.size(), f);
}
static FILE* open_npy(const std::string& path, size_t ncols) {
  FILE* f = fopen(path.c_str(), "wb");
  if (!f) { perror(path.c_str()); exit(3); }
  setvbuf(f, nullptr, _IOFBF, 1 << 20);
  write_npy_header(f, 0, ncols);
  return f;
}

static std::string jesc(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(c); }
    else if ((unsigned char)c < 0x20) { char b[8]; snprintf(b, 8, "\\u%04x", c); o += b; }
    else o.push_back(c);
  }
  return o;
}

int main(int argc, char** argv) {
  std::string outdir, tickers, filt, filtdir;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--out" && i + 1 < argc) outdir = argv[++i];
    else if (a == "--tickers" && i + 1 < argc) tickers = argv[++i];
    else if (a == "--levels" && i + 1 < argc) levels = atoi(argv[++i]);
    else if (a == "--filtered-itch" && i + 1 < argc) filt = argv[++i];
    else if (a == "--filtered-dir" && i + 1 < argc) filtdir = argv[++i];
    else { fprintf(stderr, "usage: itch2lobster --out DIR --tickers A,B,.. [--levels N] [--filtered-itch F.gz] [--filtered-dir D] < itch\n"); return 2; }
  }
  if (outdir.empty() || tickers.empty()) { fprintf(stderr, "need --out and --tickers\n"); return 2; }
  {
    size_t p = 0;
    while (p <= tickers.size()) {
      size_t q = tickers.find(',', p);
      if (q == std::string::npos) q = tickers.size();
      std::string t = tickers.substr(p, q - p);
      if (!t.empty()) { name2sym[t] = (int)syms.size(); Sym s; s.name = t; syms.push_back(s); }
      p = q + 1;
    }
  }
  orders.reserve(1 << 22);
  for (auto& s : syms) {
    s.frows = open_npy(outdir + "/" + s.name + ".msg.npy", 8);
    if (levels > 0) s.fbook = open_npy(outdir + "/" + s.name + ".book" + std::to_string(levels) + ".npy", 4 * levels);
    if (!filtdir.empty()) {
      s.fitch = gzopen((filtdir + "/" + s.name + ".itch.gz").c_str(), "wb1");
      if (!s.fitch) { perror("filtered-dir"); return 3; }
    }
  }
  gzFile fz = nullptr;
  if (!filt.empty()) { fz = gzopen(filt.c_str(), "wb1"); if (!fz) { perror("filtered"); return 3; } }

  const size_t BUF = 1 << 24;
  std::vector<unsigned char> buf(BUF + 70000);
  size_t have = 0, pos = 0;
  bool eof = false;
  int64_t last_t = 0;
  while (true) {
    if (have - pos < 2 + 65535 && !eof) {
      memmove(buf.data(), buf.data() + pos, have - pos);
      have -= pos; pos = 0;
      size_t r = fread(buf.data() + have, 1, BUF - have + 65537, stdin);
      if (r == 0) eof = true;
      have += r;
    }
    if (have - pos < 2) break;
    uint16_t len = be16(&buf[pos]);
    if (have - pos < (size_t)len + 2) {
      if (eof) { fprintf(stderr, "truncated tail (%zu bytes)\n", have - pos); break; }
      continue;
    }
    const unsigned char* m = &buf[pos + 2];
    pos += 2 + len;
    if (len == 0) continue;
    n_msgs++;
    char type = (char)m[0];
    global_counts[type]++;
    if (len < 11) continue;
    int locate = be16(m + 1);
    int64_t t = (int64_t)be48(m + 5);
    last_t = t;
    if (type == 'S') {
      if (fz) { gzwrite(fz, m - 2, len + 2); }
      for (auto& s : syms) if (s.fitch) gzwrite(s.fitch, m - 2, len + 2);
      continue;
    }
    if (type == 'R' && len >= 39) {
      std::string nm = trim8(m + 11);
      auto it = name2sym.find(nm);
      if (it != name2sym.end()) {
        Sym& s = syms[it->second];
        s.locate = locate;
        locate2sym[locate] = it->second;
        s.market_cat = std::string(1, (char)m[19]);
        s.fin_status = std::string(1, (char)m[20]);
        s.round_lot = be32(m + 21);
        s.round_lots_only = m[25] == 'Y';
        s.issue_class = std::string(1, (char)m[26]);
        s.issue_sub = std::string((const char*)m + 27, 2);
        s.auth = std::string(1, (char)m[29]);
        s.ssti = std::string(1, (char)m[30]);
        s.ipo = std::string(1, (char)m[31]);
        s.luld = std::string(1, (char)m[32]);
        s.etp = std::string(1, (char)m[33]);
        s.etp_lev = be32(m + 34);
        s.inv = std::string(1, (char)m[38]);
      }
    }
    auto li = locate2sym.find(locate);
    if (li == locate2sym.end()) continue;
    Sym& s = syms[li->second];
    s.counts[type]++;
    if (fz) gzwrite(fz, m - 2, len + 2);
    if (s.fitch) gzwrite(s.fitch, m - 2, len + 2);
    switch (type) {
      case 'A':
      case 'F': {
        uint64_t id = be64(m + 11);
        int side = m[19] == 'B' ? 1 : -1;
        int64_t sh = be32(m + 20);
        int64_t px = be32(m + 32);
        if (orders.count(id)) anomaly(s, "duplicate add id");
        orders[id] = Order{li->second, (int8_t)side, px, sh};
        book_add(s, side, px, sh);
        emit(s, t, 1, (int64_t)id, sh, px, side, type, 0);
        break;
      }
      case 'E':
      case 'C':
      case 'X': {
        uint64_t id = be64(m + 11);
        int64_t sh = be32(m + 19);
        auto oi = orders.find(id);
        if (oi == orders.end()) { anomaly(s, std::string("unknown id in ") + type); break; }
        Order& o = oi->second;
        if (sh > o.shares) { anomaly(s, std::string("over-size ") + type); sh = o.shares; }
        o.shares -= sh;
        book_sub(s, o.side, o.price, sh);
        int64_t px = o.price, side = o.side;
        bool gone = o.shares == 0;
        if (gone) orders.erase(oi);
        if (type == 'E') {
          emit(s, t, 4, (int64_t)id, sh, px, side, type, 0);
          s.last_trade_px = px;
        } else if (type == 'C') {
          int64_t xpx = be32(m + 32);
          bool printable = m[31] == 'Y';
          if (printable) { emit(s, t, 4, (int64_t)id, sh, px, side, type, xpx); s.last_trade_px = px; }
          else emit(s, t, gone ? 3 : 2, (int64_t)id, sh, px, side, 'c', xpx);
        } else {
          emit(s, t, gone ? 3 : 2, (int64_t)id, sh, px, side, type, 0);
        }
        break;
      }
      case 'D': {
        uint64_t id = be64(m + 11);
        auto oi = orders.find(id);
        if (oi == orders.end()) { anomaly(s, "unknown id in D"); break; }
        Order o = oi->second;
        orders.erase(oi);
        book_sub(s, o.side, o.price, o.shares);
        emit(s, t, 3, (int64_t)id, o.shares, o.price, o.side, 'D', 0);
        break;
      }
      case 'U': {
        uint64_t oid = be64(m + 11), nid = be64(m + 19);
        int64_t sh = be32(m + 27), px = be32(m + 31);
        auto oi = orders.find(oid);
        if (oi == orders.end()) { anomaly(s, "unknown id in U"); break; }
        Order o = oi->second;
        orders.erase(oi);
        book_sub(s, o.side, o.price, o.shares);
        emit(s, t, 3, (int64_t)oid, o.shares, o.price, o.side, 'U', 0);
        if (orders.count(nid)) anomaly(s, "duplicate replace id");
        orders[nid] = Order{li->second, o.side, px, sh};
        book_add(s, o.side, px, sh);
        emit(s, t, 1, (int64_t)nid, sh, px, o.side, 'U', 0);
        break;
      }
      case 'P': {
        int64_t sh = be32(m + 20), px = be32(m + 32);
        int sign;
        bool two = !s.bids.empty() && !s.asks.empty();
        // compare 2*px with bid+ask to stay in integers
        int64_t cmp = two ? 2 * px - (s.bids.rbegin()->first + s.asks.begin()->first) : 0;
        if (two && cmp > 0) sign = -1;
        else if (two && cmp < 0) sign = 1;
        else if (s.last_trade_px > 0 && px > s.last_trade_px) sign = -1;
        else if (s.last_trade_px > 0 && px < s.last_trade_px) sign = 1;
        else sign = s.last_p_sign;
        s.last_p_sign = sign;
        s.last_trade_px = px;
        emit(s, t, 5, 0, sh, px, sign, 'P', 0);
        break;
      }
      case 'Q': {
        int64_t sh = (int64_t)be64(m + 11), px = be32(m + 27);
        emit(s, t, 6, 0, sh, px, 0, 'Q', (int64_t)(unsigned char)m[39]);
        break;
      }
      case 'H': {
        char st = (char)m[19];
        int64_t code = (st == 'H' || st == 'P') ? -1 : (st == 'Q' ? 0 : 1);
        char reason[5]; memcpy(reason, m + 21, 4); reason[4] = 0;
        char b[96];
        snprintf(b, sizeof b, "%lld %c %s", (long long)t, st, reason);
        s.actions.push_back(b);
        emit(s, t, 7, 0, 0, code, -1, 'H', (int64_t)(unsigned char)st);
        break;
      }
      default:
        break;
    }
  }
  if (fz) gzclose(fz);

  for (auto& s : syms) {
    write_npy_header(s.frows, s.nrows, 8); fclose(s.frows);
    if (s.fbook) { write_npy_header(s.fbook, s.nrows, 4 * levels); fclose(s.fbook); }
    if (s.fitch) gzclose(s.fitch);
  }
  std::string mp = outdir + "/meta.json";
  FILE* f = fopen(mp.c_str(), "w");
  fprintf(f, "{\n  \"n_messages\": %lld,\n  \"last_timestamp_ns\": %lld,\n  \"live_orders_at_end\": %zu,\n  \"global_counts\": {", (long long)n_msgs, (long long)last_t, orders.size());
  bool first = true;
  for (auto& kv : global_counts) { fprintf(f, "%s\"%c\": %lld", first ? "" : ", ", kv.first, (long long)kv.second); first = false; }
  fprintf(f, "},\n  \"symbols\": {\n");
  for (size_t i = 0; i < syms.size(); i++) {
    auto& s = syms[i];
    fprintf(f, "    \"%s\": {\"locate\": %d, \"rows\": %zu, \"round_lot\": %lld, \"round_lots_only\": %d, \"market_category\": \"%s\", \"financial_status\": \"%s\", \"issue_classification\": \"%s\", \"issue_subtype\": \"%s\", \"authenticity\": \"%s\", \"short_sale_threshold\": \"%s\", \"ipo_flag\": \"%s\", \"luld_tier\": \"%s\", \"etp_flag\": \"%s\", \"etp_leverage\": %lld, \"inverse\": \"%s\", \"anomalies\": %lld, \"anomaly_examples\": [",
            jesc(s.name).c_str(), s.locate, s.nrows, (long long)s.round_lot, s.round_lots_only,
            jesc(s.market_cat).c_str(), jesc(s.fin_status).c_str(), jesc(s.issue_class).c_str(), jesc(s.issue_sub).c_str(),
            jesc(s.auth).c_str(), jesc(s.ssti).c_str(), jesc(s.ipo).c_str(), jesc(s.luld).c_str(), jesc(s.etp).c_str(),
            (long long)s.etp_lev, jesc(s.inv).c_str(), (long long)s.anomalies);
    for (size_t k = 0; k < s.anomaly_examples.size(); k++) fprintf(f, "%s\"%s\"", k ? ", " : "", jesc(s.anomaly_examples[k]).c_str());
    fprintf(f, "], \"trading_actions\": [");
    for (size_t k = 0; k < s.actions.size(); k++) fprintf(f, "%s\"%s\"", k ? ", " : "", jesc(s.actions[k]).c_str());
    fprintf(f, "], \"itch_counts\": {");
    bool fi = true;
    for (auto& kv : s.counts) { fprintf(f, "%s\"%c\": %lld", fi ? "" : ", ", kv.first, (long long)kv.second); fi = false; }
    fprintf(f, "}}%s\n", i + 1 < syms.size() ? "," : "");
  }
  fprintf(f, "  }\n}\n");
  fclose(f);
  fprintf(stderr, "done: %lld messages\n", (long long)n_msgs);
  return 0;
}
