// rows2books: rebuild LOBSTER top-N books from itch2lobster rows (fixed).
//   rows2books <in.msg.npy> <out.bookN.npy> [N=10] [start_row=0]
// With start_row > 0 every row is still applied, but books are written only for rows >= start_row.
// Applies type 1 (add), 2/3/4 (reduce the named order) row by row, exactly as itch2lobster's
// own book does (types 5/6/7 leave the book unchanged) and writes the state after every row.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

static const int64_t ASK_DUMMY = 9999999999LL, BID_DUMMY = -9999999999LL;

static bool read_npy_header(FILE* f, size_t& rows, size_t& cols) {
  unsigned char magic[10];
  if (fread(magic, 1, 10, f) != 10 || memcmp(magic, "\x93NUMPY", 6) != 0) return false;
  size_t hl = magic[8] | (magic[9] << 8);
  if (magic[6] != 1) return false;
  std::string h(hl, ' ');
  if (fread(&h[0], 1, hl, f) != hl) return false;
  if (h.find("'<i8'") == std::string::npos || h.find("'fortran_order': False") == std::string::npos) return false;
  size_t p = h.find("'shape': (");
  if (p == std::string::npos) return false;
  rows = strtoull(h.c_str() + p + 10, nullptr, 10);
  size_t c = h.find(',', p + 10);
  cols = strtoull(h.c_str() + c + 1, nullptr, 10);
  return true;
}

// every fwrite return is checked: a short write (e.g. a full /dev/shm) must fail the whole run,
// not leave a truncated book file that np.load reads as a successful-but-wrong result and the
// trusted caller then "completes" with the CST fallback instead of retrying on disk.
static bool wr(const void* p, size_t sz, size_t n, FILE* f) {
  return fwrite(p, sz, n, f) == n;
}

static bool write_header(FILE* f, size_t n, size_t c) {
  char hdr[256];
  int k = snprintf(hdr, sizeof hdr, "{'descr': '<i8', 'fortran_order': False, 'shape': (%zu, %zu), }", n, c);
  std::string h(hdr, k);
  h.append(128 - 10 - 1 - h.size(), ' ');
  h.push_back('\n');
  unsigned char magic[10] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, 0, 0};
  magic[8] = h.size() & 0xff; magic[9] = h.size() >> 8;
  return wr(magic, 1, 10, f) && wr(h.data(), 1, h.size(), f);
}

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: rows2books in.msg.npy out.npy [N]\n"); return 2; }
  int L = argc > 3 ? atoi(argv[3]) : 10;
  size_t start = argc > 4 ? strtoull(argv[4], nullptr, 10) : 0;
  FILE* f = fopen(argv[1], "rb");
  if (!f) { perror(argv[1]); return 3; }
  size_t n, c;
  if (!read_npy_header(f, n, c) || c < 6) { fprintf(stderr, "bad npy %s\n", argv[1]); return 3; }
  FILE* o = fopen(argv[2], "wb");
  if (!o) { perror(argv[2]); return 3; }
  setvbuf(o, nullptr, _IOFBF, 1 << 22);
  if (start > n) start = n;
  if (!write_header(o, n - start, 4 * L)) { fprintf(stderr, "write failed (header)\n"); fclose(o); fclose(f); return 6; }
  std::map<int64_t, int64_t> bids, asks;
  struct Ord { int8_t side; int64_t px, sh; };
  std::unordered_map<int64_t, Ord> orders;
  orders.reserve(1 << 20);
  std::vector<int64_t> r(c), b(4 * L);
  long bad = 0;
  for (size_t i = 0; i < n; i++) {
    if (fread(r.data(), sizeof(int64_t), c, f) != c) { fprintf(stderr, "short read\n"); return 4; }
    int64_t type = r[1], id = r[2], sz = r[3], px = r[4], dir = r[5];
    if (type == 1) {
      orders[id] = Ord{(int8_t)dir, px, sz};
      (dir > 0 ? bids : asks)[px] += sz;
    } else if (type >= 2 && type <= 4) {
      auto it = orders.find(id);
      if (it == orders.end()) { bad++; }
      else {
        auto& m = it->second.side > 0 ? bids : asks;
        auto lv = m.find(it->second.px);
        if (lv != m.end()) { lv->second -= sz; if (lv->second <= 0) m.erase(lv); } else bad++;
        it->second.sh -= sz;
        if (it->second.sh <= 0) orders.erase(it);
      }
    }
    if (i < start) continue;
    auto ai = asks.begin();
    auto bi = bids.rbegin();
    for (int l = 0; l < L; l++) {
      if (ai != asks.end()) { b[4 * l] = ai->first; b[4 * l + 1] = ai->second; ++ai; }
      else { b[4 * l] = ASK_DUMMY; b[4 * l + 1] = 0; }
      if (bi != bids.rend()) { b[4 * l + 2] = bi->first; b[4 * l + 3] = bi->second; ++bi; }
      else { b[4 * l + 2] = BID_DUMMY; b[4 * l + 3] = 0; }
    }
    if (!wr(b.data(), sizeof(int64_t), b.size(), o)) { fprintf(stderr, "write failed (row %zu)\n", i); fclose(o); fclose(f); return 6; }
  }
  // fflush/fclose surface a deferred short write (buffered output flushed here, e.g. ENOSPC)
  if (fflush(o) != 0 || ferror(o)) { fprintf(stderr, "write failed (flush)\n"); fclose(o); fclose(f); return 6; }
  if (fclose(o) != 0) { fprintf(stderr, "write failed (close)\n"); fclose(f); return 6; }
  fclose(f);
  if (bad) { fprintf(stderr, "inconsistent rows: %ld\n", bad); return 5; }
  return 0;
}
