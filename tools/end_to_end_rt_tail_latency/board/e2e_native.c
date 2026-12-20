/* Native critical loop of the PC -> board -> PC server (research tool; Z-Turn, gcc 7.3).
 *
 * Python (the validated PYNQ 2.4 driver) loads the overlay, allocates the DMA buffers with
 * Xlnk.cma_array (physically contiguous, NON-cacheable on this image: flush()/invalidate() are
 * no-ops), sets vote_k, accepts the TCP connection and reads the hello. It then hands this
 * function the virtual pointers of PYNQ's OWN register mappings (dma.mmio.array,
 * ip.mmio.array) and buffers. This file opens no device and maps nothing.
 *
 * Register semantics are those of pynq/lib/dma.py (PYNQ 2.4) and fault_classifier.py:
 *   channel base MM2S 0x00, S2MM 0x30; control +0x00, status +0x04 (bit0 halted, bit1 idle,
 *   bits 4..6 internal/slave/decode error), address +0x18, length +0x28 (write starts it).
 *   Per window: arm S2MM (out buffer) first, then MM2S (in buffer); completion = idle bit.
 *   Result: 4 int32 logits from the out buffer; pred_class with its ap_vld checked (clear on
 *   read), FPGA class must equal the first-max argmax of the logits; vote_class / vote_count
 *   with their ap_vld checked. Read order as in the driver.
 * Every busy-wait is bounded (DMA timeout); idle time is spent in ppoll().
 *
 * Wire protocol and result record are identical to opt_server.py (RES "<IIbbb4h8dIH").
 * Optional: the same record is also sent as a UDP datagram b'U' + RES (dual result path,
 * for diagnosis and as a UDP-result transport); the send order alternates per window.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <linux/sockios.h>
#include <netinet/in.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <time.h>

#define SAMPLES 1024
#define CH 8
#define WORDS (SAMPLES * CH)
#define NCOL 20
#define RES_SIZE 89
enum { C_SEQ, C_IDX, C_CLS, C_VC, C_VN, C_L0, C_L1, C_L2, C_L3, C_TFIRST, C_TLHDR, C_TLRX,
       C_TSTART, C_TSD, C_TDONE, C_TVOTE, C_TTX, C_TTXEND, C_TACK, C_FLAGS };

struct cfg {
    int fd;                      /* connected TCP socket (non-blocking set here) */
    int udp_fd;                  /* -1: no UDP result path */
    uint32_t udp_ip_be;          /* peer address for UDP results (network order) */
    uint16_t udp_port_be;
    int n_chunks, cwords;
    int32_t *inbuf; uint32_t in_phys; uint32_t in_bytes;
    int32_t *outbuf; uint32_t out_phys; uint32_t out_bytes;
    volatile uint32_t *dma;      /* PYNQ's mapping of axi_dma_0 */
    volatile uint32_t *ip;       /* PYNQ's mapping of transformer_top_0 */
    int class_vld, class_reg, vc_vld, vn_vld, vc_reg, vn_reg;   /* byte offsets, -1 = absent */
    int has_vote;
    double idle_poll_s;          /* 0: plain ppoll with 5 s timeout */
    double dma_timeout_s;        /* bound on every DMA wait */
    double start_guard_s;        /* idle-bit deassert guard after a length write */
    int ack_probe;
    int udp_tcp_order;           /* 0 alternate, 1 TCP first, 2 UDP first, 3 UDP only */
    int udp_fd2;                 /* -1: no second UDP flow (different board source port) */
    uint32_t udp2_ip_be;
    uint16_t udp2_port_be;
};

static inline double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static inline uint32_t rd(volatile uint32_t *b, int off) { return b[off >> 2]; }
static inline void wr(volatile uint32_t *b, int off, uint32_t v) { b[off >> 2] = v; }

static int send_all(int fd, const uint8_t *p, int n)
{
    while (n > 0) {
        ssize_t r = send(fd, p, (size_t)n, MSG_DONTWAIT | MSG_NOSIGNAL);
        if (r > 0) { p += r; n -= (int)r; continue; }
        if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            struct pollfd q = {fd, POLLOUT, 0};
            if (poll(&q, 1, 1000) <= 0) return -1;
            continue;
        }
        return -1;
    }
    return 0;
}

static void put32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static void put16(uint8_t *p, uint16_t v) { memcpy(p, &v, 2); }
static void putd(uint8_t *p, double v) { memcpy(p, &v, 8); }

/* returns number of processed windows (>= 0) or -1 on abort; err holds the reason */
int run_loop(const struct cfg *c, double *rows, int max_rows, char *err, int errlen,
             int *quit_seen_out, int *protocol_errors_out)
{
    const int fd = c->fd;
    const int MM2S = 0x00, S2MM = 0x30;
    uint8_t hdr[13];
    int st = 0, need = 1, got = 0;          /* st: 0 tag, 1 header, 2 payload */
    int cur_seq = 0, cur_idx = 0, cur_chunk = 0, expect_chunk = 0, expect_seq = 0;
    int fill_active = 0, fill_seq = 0, fill_idx = 0, fill_flags = 0;
    double fill_first = 0, fill_lhdr = 0;
    int ready = 0, ready_seq = 0, ready_idx = 0, ready_flags = 0;
    double ready_first = 0, ready_lhdr = 0, ready_lrx = 0;
    int in_free = 1, quit = 0, n = 0, perr = 0;
    int inflight = 0, phase = 0, mm2s_busy = 0, s2mm_busy = 0, first_mm2s = 1, first_s2mm = 1;
    int w_seq = 0, w_idx = 0, w_flags = 0;
    double w_first = 0, w_lhdr = 0, w_lrx = 0, w_start = 0, w_sd = 0;
    int ack_row = -1;
    double idle_since = -1;
    uint8_t rec[1 + RES_SIZE];
    uint8_t *inb = (uint8_t *)c->inbuf;
    const int cbytes = c->cwords * 4;
    struct sockaddr_in ua;
    memset(&ua, 0, sizeof ua);
    ua.sin_family = AF_INET;
    ua.sin_addr.s_addr = c->udp_ip_be;
    ua.sin_port = c->udp_port_be;
    struct sockaddr_in ua2;
    memset(&ua2, 0, sizeof ua2);
    ua2.sin_family = AF_INET;
    ua2.sin_addr.s_addr = c->udp2_ip_be;
    ua2.sin_port = c->udp2_port_be;
    err[0] = 0;

#define ABORT(...) do { snprintf(err, (size_t)errlen, __VA_ARGS__); goto out; } while (0)

    for (;;) {
        double t = now_s();
        if (ack_row >= 0) {
            int q = 0;
            if (ioctl(fd, SIOCOUTQ, &q) == 0 && q == 0) { rows[ack_row * NCOL + C_TACK] = t; ack_row = -1; }
        }
        /* ---------------- DMA progress ---------------- */
        if (inflight) {
            if (phase == 0) {
                uint32_t s = rd(c->dma, MM2S + 4);
                if (s & 0x70) ABORT("MM2S error status 0x%08x", s);
                if (!(s & 2)) mm2s_busy = 1;
                if ((s & 2) && (mm2s_busy || t - w_start > c->start_guard_s)) {
                    w_sd = now_s();
                    phase = 1;
                    in_free = 1;            /* MM2S has consumed the whole input window */
                    if (!mm2s_busy) w_flags |= 4;   /* idle never observed low (recorded) */
                } else if (t - w_start > c->dma_timeout_s) ABORT("MM2S timeout");
            }
            if (phase == 1) {
                uint32_t s = rd(c->dma, S2MM + 4);
                if (s & 0x70) ABORT("S2MM error status 0x%08x", s);
                if (!(s & 2)) s2mm_busy = 1;
                if ((s & 2) && (s2mm_busy || t - w_start > c->start_guard_s)) {
                    double t_done = now_s();
                    int32_t lg[4];
                    for (int i = 0; i < 4; ++i) lg[i] = ((volatile int32_t *)c->outbuf)[i];
                    int am = 0;
                    for (int i = 1; i < 4; ++i) if (lg[i] > lg[am]) am = i;   /* first max wins */
                    if (c->class_vld >= 0 && !(rd(c->ip, c->class_vld) & 1)) ABORT("pred_class ap_vld not set");
                    int hw = (int)rd(c->ip, c->class_reg);
                    int vc = -1, vn = -1;
                    if (c->has_vote) {
                        if (c->vc_vld >= 0 && !(rd(c->ip, c->vc_vld) & 1)) ABORT("vote_class ap_vld not set");
                        if (c->vn_vld >= 0 && !(rd(c->ip, c->vn_vld) & 1)) ABORT("vote_count ap_vld not set");
                        vc = (int)rd(c->ip, c->vc_reg);
                        vn = (int)rd(c->ip, c->vn_reg);
                    }
                    if (hw != am) ABORT("FPGA pred_class=%d != argmax=%d (seq %d)", hw, am, w_seq);
                    double t_vote = now_s();
                    if (!s2mm_busy) w_flags |= 8;
                    rec[0] = 'R';
                    uint8_t *p = rec + 1;
                    put32(p, (uint32_t)w_seq); put32(p + 4, (uint32_t)w_idx);
                    p[8] = (uint8_t)hw; p[9] = (uint8_t)vc; p[10] = (uint8_t)vn;
                    for (int i = 0; i < 4; ++i) put16(p + 11 + 2 * i, (uint16_t)(int16_t)lg[i]);
                    double ts[8] = {w_first, w_lhdr, w_lrx, w_start, w_sd, t_done, t_vote, 0};
                    double t_tx = now_s();
                    ts[7] = t_tx;
                    for (int i = 0; i < 8; ++i) putd(p + 19 + 8 * i, ts[i]);
                    put32(p + 83, (uint32_t)c->n_chunks); put16(p + 87, (uint16_t)w_flags);
                    int udp_first = c->udp_fd >= 0 && (c->udp_tcp_order == 2 || c->udp_tcp_order == 3 ||
                                                       (c->udp_tcp_order == 0 && (w_seq & 1)));
                    if (udp_first) {
                        rec[0] = 'U';
                        sendto(c->udp_fd, rec, sizeof rec, MSG_DONTWAIT, (struct sockaddr *)&ua, sizeof ua);
                        rec[0] = 'R';
                    }
                    if (c->udp_tcp_order != 3 || c->udp_fd < 0)
                        if (send_all(fd, rec, sizeof rec)) ABORT("result send failed (errno %d)", errno);
                    if (c->udp_fd >= 0 && !udp_first) {
                        rec[0] = 'U';
                        sendto(c->udp_fd, rec, sizeof rec, MSG_DONTWAIT, (struct sockaddr *)&ua, sizeof ua);
                    }
                    if (c->udp_fd2 >= 0) {
                        rec[0] = 'U';
                        sendto(c->udp_fd2, rec, sizeof rec, MSG_DONTWAIT, (struct sockaddr *)&ua2, sizeof ua2);
                    }
                    double t_txe = now_s();
                    if (n < max_rows) {
                        double *r = rows + n * NCOL;
                        r[C_SEQ] = w_seq; r[C_IDX] = w_idx; r[C_CLS] = hw; r[C_VC] = vc; r[C_VN] = vn;
                        for (int i = 0; i < 4; ++i) r[C_L0 + i] = lg[i];
                        r[C_TFIRST] = w_first; r[C_TLHDR] = w_lhdr; r[C_TLRX] = w_lrx; r[C_TSTART] = w_start;
                        r[C_TSD] = w_sd; r[C_TDONE] = t_done; r[C_TVOTE] = t_vote; r[C_TTX] = t_tx;
                        r[C_TTXEND] = t_txe; r[C_TACK] = -1; r[C_FLAGS] = w_flags;
                        if (c->ack_probe) ack_row = n;
                        ++n;
                    }
                    inflight = 0;
                } else if (t - w_start > c->dma_timeout_s) ABORT("S2MM timeout (seq %d)", w_seq);
            }
        }
        if (!inflight && ready) {
            /* arm S2MM first, then MM2S -- the order and checks of the PYNQ driver */
            uint32_t s2 = rd(c->dma, S2MM + 4), s1 = rd(c->dma, MM2S + 4);
            if (s2 & 1) ABORT("S2MM channel not started");
            if (s1 & 1) ABORT("MM2S channel not started");
            if (!(s2 & 2) && !first_s2mm) ABORT("S2MM not idle");
            if (!(s1 & 2) && !first_mm2s) ABORT("MM2S not idle");
            w_start = now_s();
            wr(c->dma, S2MM + 0x18, c->out_phys);
            wr(c->dma, S2MM + 0x28, c->out_bytes);
            wr(c->dma, MM2S + 0x18, c->in_phys);
            wr(c->dma, MM2S + 0x28, c->in_bytes);
            first_s2mm = first_mm2s = 0;
            inflight = 1; phase = 0; mm2s_busy = s2mm_busy = 0;
            w_seq = ready_seq; w_idx = ready_idx; w_flags = ready_flags;
            w_first = ready_first; w_lhdr = ready_lhdr; w_lrx = ready_lrx;
            ready = 0; in_free = 0;
            continue;
        }
        if (quit && !inflight && !ready) break;
        if (!in_free || ready || quit) continue;
        /* ---------------- socket ---------------- */
        uint8_t *dst = st == 2 ? inb + (size_t)cur_chunk * cbytes + got : hdr + got;
        ssize_t r = recv(fd, dst, (size_t)(need - got), MSG_DONTWAIT);
        if (r < 0) {
            if (errno != EAGAIN && errno != EWOULDBLOCK) ABORT("recv errno %d", errno);
            if (!inflight) {
                double wait = c->idle_poll_s > 0 ? c->idle_poll_s : 5.0;
                struct timespec ts = {(time_t)wait, (long)((wait - (double)(time_t)wait) * 1e9)};
                struct pollfd q = {fd, POLLIN, 0};
                int pr = ppoll(&q, 1, &ts, NULL);
                if (pr > 0) idle_since = -1;
                else {
                    if (idle_since < 0) idle_since = now_s();
                    if (now_s() - idle_since > 5.0) ABORT("receive timeout (5 s idle)");
                }
            }
            continue;
        }
        if (r == 0) ABORT("peer closed before Q");
        got += (int)r;
        if (got < need) continue;
        double tn = now_s();
        if (st == 0) {
            if (hdr[0] == 'C') { st = 1; need = 13; got = 1; }
            else if (hdr[0] == 'N') { got = 0; }
            else if (hdr[0] == 'Q') { quit = 1; got = 0; }
            else ABORT("unexpected tag %d", hdr[0]);
        } else if (st == 1) {
            uint32_t seq, idx; uint16_t ch, nch;
            memcpy(&seq, hdr + 1, 4); memcpy(&idx, hdr + 5, 4);
            memcpy(&ch, hdr + 9, 2); memcpy(&nch, hdr + 11, 2);
            if ((int)nch != c->n_chunks || (int)ch >= c->n_chunks) ABORT("bad chunk header %u/%u", ch, nch);
            if (!fill_active) {
                fill_flags = 0;
                if (ch != 0) fill_flags |= 2;
                if ((int)seq != expect_seq) fill_flags |= 1;
                fill_active = 1; fill_seq = (int)seq; fill_idx = (int)idx; fill_first = tn;
            } else if ((int)seq != fill_seq || (int)ch != expect_chunk)
                ABORT("chunk order: got %u/%u expected %d/%d", seq, ch, fill_seq, expect_chunk);
            fill_lhdr = tn;
            cur_seq = (int)seq; cur_idx = (int)idx; cur_chunk = (int)ch;
            st = 2; need = cbytes; got = 0;
        } else {
            expect_chunk = cur_chunk + 1;
            if (expect_chunk == c->n_chunks) {
                ready = 1; ready_seq = fill_seq; ready_idx = fill_idx; ready_flags = fill_flags;
                ready_first = fill_first; ready_lhdr = fill_lhdr; ready_lrx = now_s();
                if (fill_flags) ++perr;
                fill_active = 0; expect_chunk = 0; expect_seq = cur_seq + 1;
            }
            st = 0; need = 1; got = 0;
        }
        (void)cur_idx;
    }
    *quit_seen_out = quit;
    *protocol_errors_out = perr;
    return n;
out:
    *quit_seen_out = quit;
    *protocol_errors_out = perr;
    return -1 - n;               /* -(processed + 1): caller recovers the row count */
}
