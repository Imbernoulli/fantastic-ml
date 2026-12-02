// rows2l3: L3 book (time priority) just before a given row of itch2lobster rows (fixed).
//   rows2l3 <in.msg.npy> <row> <out.npy>
// Output int64 [n, 4]: (order_id, side, price, size) in the order the orders were added, which is
// time priority within each price level. Same replay rule as rows2books / lobkit.data.l3_snapshots.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

static bool read_hdr(FILE* f, size_t& rows, size_t& cols) {
  unsigned char m[10];
  if (fread(m, 1, 10, f) != 10 || memcmp(m, "\x93NUMPY", 6) || m[6] != 1) return false;
  size_t hl = m[8] | (m[9] << 8);
  std::string h(hl, ' ');
  if (fread(&h[0], 1, hl, f) != hl) return false;
  size_t p = h.find("'shape': (");
  if (p == std::string::npos || h.find("'<i8'") == std::string::npos) return false;
  rows = strtoull(h.c_str() + p + 10, nullptr, 10);
  cols = strtoull(h.c_str() + h.find(',', p + 10) + 1, nullptr, 10);
  return true;
}

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: rows2l3 in.msg.npy row out.npy\n"); return 2; }
  size_t stop = strtoull(argv[2], nullptr, 10);
  FILE* f = fopen(argv[1], "rb");
  if (!f) { perror(argv[1]); return 3; }
  size_t n, c;
  if (!read_hdr(f, n, c) || c < 6) { fprintf(stderr, "bad npy\n"); return 3; }
  if (stop > n) stop = n;
  struct O { int64_t side, px, sz; size_t pos; };
  std::unordered_map<int64_t, O> live;
  live.reserve(1 << 20);
  std::vector<int64_t> order;
  std::vector<int64_t> r(c);
  for (size_t i = 0; i < stop; i++) {
    if (fread(r.data(), 8, c, f) != c) return 4;
    int64_t t = r[1], id = r[2];
    if (t == 1) { live[id] = O{r[5], r[4], r[3], order.size()}; order.push_back(id); }
    else if (t >= 2 && t <= 4) {
      auto it = live.find(id);
      if (it != live.end()) { it->second.sz -= r[3]; if (it->second.sz <= 0) live.erase(it); }
    }
  }
  fclose(f);
  std::vector<int64_t> out;
  out.reserve(live.size() * 4);
  for (size_t k = 0; k < order.size(); k++) {
    auto it = live.find(order[k]);
    if (it == live.end() || it->second.pos != k) continue;
    out.push_back(order[k]); out.push_back(it->second.side); out.push_back(it->second.px); out.push_back(it->second.sz);
  }
  FILE* o = fopen(argv[3], "wb");
  if (!o) { perror(argv[3]); return 3; }
  char hdr[256];
  int k = snprintf(hdr, sizeof hdr, "{'descr': '<i8', 'fortran_order': False, 'shape': (%zu, 4), }", out.size() / 4);
  std::string h(hdr, k);
  h.append(128 - 10 - 1 - h.size(), ' ');
  h.push_back('\n');
  unsigned char m[10] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, 0, 0};
  m[8] = h.size() & 0xff; m[9] = h.size() >> 8;
  fwrite(m, 1, 10, o); fwrite(h.data(), 1, h.size(), o);
  if (!out.empty()) fwrite(out.data(), 8, out.size(), o);
  fclose(o);
  return 0;
}
