// Native PC client for the PC -> board -> PC real-time experiments (Windows, research tool).
//
// Window k is acquired over [A_k, R_k), A_k = T0 + k*P, R_k = A_k + P (P = 1024/50 kHz).
// Chunk j (C samples) of window k becomes available at A_k + (j+1)*C/fs and is sent no
// earlier than that (causal; no future samples). With C = 1024 the whole window is sent at R_k,
// which is the original complete-window contract. All times are QueryPerformanceCounter on
// this PC; board timestamps are only differenced against board timestamps.
//
// Threads: sender (absolute releases: high-resolution waitable timer, then a bounded spin),
// receiver (blocking recv, timestamp immediately). No shared interpreter lock, so a result is
// stamped when it arrives, not when another thread yields.
//
// usage: rt_client host port windows.i32 n_unique n_total chunk_samples fmt(i32|p24)
//                  nudge_us spin_us[/other_spin_us] prio(normal|high|mmcss) out_prefix
// spin_us applies to the last chunk of each window (the deadline-relevant send); earlier chunks
// use other_spin_us (default 200). mmcss = HIGH class + MMCSS "Pro Audio" threads (OS-throttled;
// never REALTIME_PRIORITY_CLASS).
// Optional: env RT_UDP_RESULT_PORT=<board udp port> opens a second, independent result path:
// a UDP hello (then a keep-alive every 500 ms, from its own thread) is sent to the board, which
// returns b'U' + RES for every window to the hello's source address (no inbound firewall rule
// needed). A dedicated thread timestamps each datagram; duplicates are counted; records are
// written to <out>_udp.bin (t_rx_udp per seq) and <out>_udpres.bin for byte comparison.
// Optional: env RT_GUI_UDP_PORT=<port> publishes every result (after it is timestamped) as a
// 16-byte datagram <I seq, b cls, b vote_class, b vote_count, x, d t_rx> to 127.0.0.1:<port>
// for a separate GUI process (gui_monitor.py); the GUI can never delay the receive path.
// outputs: <out>_pc.bin (n_total x 7 doubles), <out>_res.bin (n_total x RES records),
//          <out>_order.bin (uint32 seq in arrival order), <out>_meta.txt
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <mmsystem.h>
#include <avrt.h>

#include <cmath>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif

static const int SAMPLES = 1024, CH = 8, WORDS = SAMPLES * CH;
static const double FS = 50000.0, P = SAMPLES / FS;
static const int RES_SIZE = 4 + 4 + 1 + 1 + 1 + 8 + 64 + 4 + 2;   // "<IIbbb4h8dIH" = 89
enum { PC_A, PC_R, PC_FIRST_SS, PC_LAST_SS, PC_LAST_SE, PC_RX, PC_NUDGE, PC_N };

static double qpc_freq;
static inline double now_s() {
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / qpc_freq;
}

struct Waiter {
    HANDLE timer = nullptr;
    double spin_s;
    explicit Waiter(double spin) : spin_s(spin) {
        timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                       TIMER_ALL_ACCESS);
    }
    // sleep until (target - spin), then spin to target
    void until(double target) {
        double rem = target - now_s() - spin_s;
        if (rem > 0) {
            if (timer) {
                LARGE_INTEGER due;
                due.QuadPart = -(LONGLONG)(rem * 1e7);      // relative, 100 ns units
                SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE);
                WaitForSingleObject(timer, INFINITE);
            } else {
                Sleep((DWORD)(rem * 1e3));
            }
        }
        while (now_s() < target) YieldProcessor();
    }
};

static bool send_all(SOCKET s, const char* p, int n) {
    while (n > 0) {
        int r = send(s, p, n, 0);
        if (r == SOCKET_ERROR) return false;
        p += r;
        n -= r;
    }
    return true;
}

static bool recv_all(SOCKET s, char* p, int n) {
    while (n > 0) {
        int r = recv(s, p, n, 0);
        if (r <= 0) return false;
        p += r;
        n -= r;
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc != 12) {
        fprintf(stderr, "usage: rt_client host port windows.i32 n_unique n_total chunk_samples "
                        "i32|p24 nudge_us spin_us normal|high out_prefix\n");
        return 2;
    }
    const char* host = argv[1];
    const char* port = argv[2];
    const char* wpath = argv[3];
    const int n_unique = atoi(argv[4]), n_total = atoi(argv[5]), csamp = atoi(argv[6]);
    const bool p24 = std::string(argv[7]) == "p24";
    const double nudge_s = atof(argv[8]) * 1e-6;
    double spin_us = 300, other_us = 200;
    if (sscanf(argv[9], "%lf/%lf", &spin_us, &other_us) < 1) { fprintf(stderr, "bad spin\n"); return 2; }
    const double spin_s = spin_us * 1e-6, other_s = other_us * 1e-6;
    const std::string prio = argv[10];
    const bool high = prio == "high" || prio == "mmcss", mmcss = prio == "mmcss";
    const std::string out = argv[11];
    if (csamp <= 0 || SAMPLES % csamp) { fprintf(stderr, "chunk must divide 1024\n"); return 2; }
    const int nch = SAMPLES / csamp, cwords = csamp * CH, bps = p24 ? 3 : 4;
    const int cbytes = cwords * bps, hdr_bytes = 1 + 12;

    LARGE_INTEGER f;
    QueryPerformanceFrequency(&f);
    qpc_freq = (double)f.QuadPart;

    std::vector<int32_t> win((size_t)n_unique * WORDS);
    {
        FILE* fp = fopen(wpath, "rb");
        if (!fp || fread(win.data(), 4, win.size(), fp) != win.size()) {
            fprintf(stderr, "cannot read %d windows from %s\n", n_unique, wpath);
            return 2;
        }
        fclose(fp);
    }
    if (p24)                                         // reject, never clip
        for (size_t i = 0; i < win.size(); ++i)
            if (win[i] < -(1 << 23) || win[i] > (1 << 23) - 1) {
                fprintf(stderr, "value %d at %zu not representable in 24 bits\n", win[i], i);
                return 3;
            }

    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);
    addrinfo hints{}, *ai = nullptr;
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host, port, &hints, &ai) != 0) { fprintf(stderr, "resolve failed\n"); return 4; }
    SOCKET s = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
    if (connect(s, ai->ai_addr, (int)ai->ai_addrlen) != 0) { fprintf(stderr, "connect failed\n"); return 4; }
    freeaddrinfo(ai);
    BOOL one = TRUE;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char*)&one, sizeof one);

    char k65[65] = {0};
    if (!recv_all(s, k65, 65) || k65[0] != 'K') { fprintf(stderr, "server not ready\n"); return 4; }
    std::string bit_sha(k65 + 1, 64);
    char hello[13];
    hello[0] = 'H';
    uint32_t hv[3] = {p24 ? 1u : 0u, (uint32_t)csamp, (uint32_t)n_total};
    memcpy(hello + 1, hv, 12);
    if (!send_all(s, hello, 13)) { fprintf(stderr, "hello failed\n"); return 4; }

    std::vector<double> pc((size_t)n_total * PC_N, NAN);
    std::vector<char> res((size_t)n_total * RES_SIZE, 0);
    std::vector<uint32_t> order;
    order.reserve(n_total);
    std::atomic<bool> done(false);
    std::string err, rx_err;
    uint32_t end_processed = 0, end_errors = 0;
    bool end_seen = false;
    std::atomic<bool> rx_mmcss(false);

    if (high) SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);   // never REALTIME
    timeBeginPeriod(1);

    SOCKET gui = INVALID_SOCKET;
    sockaddr_in gui_addr{};
    if (const char* gp = getenv("RT_GUI_UDP_PORT")) {
        gui = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
        gui_addr.sin_family = AF_INET;
        gui_addr.sin_port = htons((u_short)atoi(gp));
        inet_pton(AF_INET, "127.0.0.1", &gui_addr.sin_addr);
    }
    SOCKET usock = INVALID_SOCKET;
    sockaddr_in uaddr{}, uaddr2{};
    bool two_flows = false;
    std::vector<double> t_udp((size_t)n_total, NAN);
    std::vector<char> udp_res((size_t)n_total * RES_SIZE, 0);
    std::atomic<long> udp_dupes(0), udp_bad(0), udp_count(0);
    std::atomic<bool> udp_stop(false);
    std::thread urx, ukeep;
    if (const char* up = getenv("RT_UDP_RESULT_PORT")) {
        usock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
        int rcvbuf = 1 << 20;
        setsockopt(usock, SOL_SOCKET, SO_RCVBUF, (const char*)&rcvbuf, sizeof rcvbuf);
        DWORD to = 200;
        setsockopt(usock, SOL_SOCKET, SO_RCVTIMEO, (const char*)&to, sizeof to);
        uaddr.sin_family = AF_INET;
        uaddr.sin_port = htons((u_short)atoi(up));
        inet_pton(AF_INET, host, &uaddr.sin_addr);
        sendto(usock, "h", 1, 0, (sockaddr*)&uaddr, sizeof uaddr);
        if (getenv("RT_UDP_FLOWS") && atoi(getenv("RT_UDP_FLOWS")) == 2) {
            uaddr2 = uaddr;
            uaddr2.sin_port = htons((u_short)(atoi(up) + 1));
            two_flows = true;
            sendto(usock, "h", 1, 0, (sockaddr*)&uaddr2, sizeof uaddr2);
        }
        urx = std::thread([&] {
            if (high) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
            DWORD ai2 = 0;
            HANDLE av2 = mmcss ? AvSetMmThreadCharacteristicsW(L"Pro Audio", &ai2) : nullptr;
            char b[256];
            while (!udp_stop) {
                int r = recv(usock, b, sizeof b, 0);
                double t = now_s();
                if (r <= 0) continue;
                if (r != 1 + RES_SIZE || b[0] != 'U') { ++udp_bad; continue; }
                uint32_t seq;
                memcpy(&seq, b + 1, 4);
                if (seq >= (uint32_t)n_total) { ++udp_bad; continue; }
                if (!std::isnan(t_udp[seq])) { ++udp_dupes; continue; }
                t_udp[seq] = t;
                memcpy(udp_res.data() + (size_t)seq * RES_SIZE, b + 1, RES_SIZE);
                ++udp_count;
            }
            if (av2) AvRevertMmThreadCharacteristics(av2);
        });
        ukeep = std::thread([&] {
            while (!udp_stop) {
                for (int i = 0; i < 50 && !udp_stop; ++i) Sleep(10);
                sendto(usock, "k", 1, 0, (sockaddr*)&uaddr, sizeof uaddr);
                if (two_flows) sendto(usock, "k", 1, 0, (sockaddr*)&uaddr2, sizeof uaddr2);
            }
        });
    }
    std::thread rx([&] {
        if (high) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
        DWORD ai = 0;
        HANDLE av = mmcss ? AvSetMmThreadCharacteristicsW(L"Pro Audio", &ai) : nullptr;
        rx_mmcss = av != nullptr;
        std::vector<char> buf(1 << 16);
        size_t have = 0;
        while (true) {
            int r = recv(s, buf.data() + have, (int)(buf.size() - have), 0);
            double t = now_s();
            if (r <= 0) {
                if (!end_seen) rx_err = "receive: connection closed/error " + std::to_string(WSAGetLastError());
                break;
            }
            have += r;
            size_t pos = 0;
            while (true) {
                if (have - pos < 1) break;
                char tag = buf[pos];
                if (tag == 'R') {
                    if (have - pos < 1 + (size_t)RES_SIZE) break;
                    uint32_t seq;
                    memcpy(&seq, buf.data() + pos + 1, 4);
                    if (seq < (uint32_t)n_total) {
                        memcpy(res.data() + (size_t)seq * RES_SIZE, buf.data() + pos + 1, RES_SIZE);
                        pc[(size_t)seq * PC_N + PC_RX] = t;
                    }
                    order.push_back(seq);
                    if (gui != INVALID_SOCKET) {
                        char g[16] = {0};
                        memcpy(g, &seq, 4);
                        memcpy(g + 4, buf.data() + pos + 9, 3);     // cls, vote_class, vote_count
                        memcpy(g + 8, &t, 8);
                        sendto(gui, g, 16, 0, (sockaddr*)&gui_addr, sizeof gui_addr);
                    }
                    pos += 1 + RES_SIZE;
                } else if (tag == 'N') {                   // board no-op nudge
                    pos += 1;
                } else if (tag == 'E') {
                    if (have - pos < 9) break;
                    memcpy(&end_processed, buf.data() + pos + 1, 4);
                    memcpy(&end_errors, buf.data() + pos + 5, 4);
                    end_seen = true;
                    pos += 9;
                } else {
                    rx_err = std::string("unexpected tag ") + std::to_string((int)tag);
                    end_seen = false;
                    done = true;
                    return;
                }
            }
            memmove(buf.data(), buf.data() + pos, have - pos);
            have -= pos;
            if (end_seen) break;
        }
        done = true;
    });

    if (high) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    DWORD txi = 0;
    HANDLE tx_av = mmcss ? AvSetMmThreadCharacteristicsW(L"Pro Audio", &txi) : nullptr;
    Waiter w(spin_s), wo(other_s);
    std::vector<char> frame(hdr_bytes + cbytes);
    const double T0 = now_s() + 1.0;
    const double dt_chunk = csamp / FS;
    bool send_ok = true;
    for (int k = 0; k < n_total && send_ok && !done; ++k) {
        const int32_t* src = win.data() + (size_t)(k % n_unique) * WORDS;
        double* row = pc.data() + (size_t)k * PC_N;
        const double A = T0 + k * P;
        row[PC_A] = A;
        row[PC_R] = A + P;
        for (int j = 0; j < nch; ++j) {
            if (j == nch - 1) w.until(A + (j + 1) * dt_chunk);   // last chunk: window complete now
            else wo.until(A + (j + 1) * dt_chunk);             // chunk j is complete now
            double ss = now_s();
            frame[0] = 'C';
            uint32_t sh[2] = {(uint32_t)k, (uint32_t)(k % n_unique)};
            uint16_t ch[2] = {(uint16_t)j, (uint16_t)nch};
            memcpy(frame.data() + 1, sh, 8);
            memcpy(frame.data() + 9, ch, 4);
            const int32_t* cs = src + (size_t)j * cwords;
            if (p24) {                                       // packing is inside the timed path
                uint8_t* d = (uint8_t*)frame.data() + hdr_bytes;
                for (int i = 0; i < cwords; ++i) {
                    uint32_t u = (uint32_t)cs[i];
                    d[3 * i] = (uint8_t)u;
                    d[3 * i + 1] = (uint8_t)(u >> 8);
                    d[3 * i + 2] = (uint8_t)(u >> 16);
                }
            } else {
                memcpy(frame.data() + hdr_bytes, cs, cbytes);
            }
            if (!send_all(s, frame.data(), (int)frame.size())) {
                err = "send: error " + std::to_string(WSAGetLastError());
                send_ok = false;
                break;
            }
            double se = now_s();
            if (j == 0) row[PC_FIRST_SS] = ss;
            if (j == nch - 1) { row[PC_LAST_SS] = ss; row[PC_LAST_SE] = se; }
        }
        if (send_ok && nudge_s > 0) {
            double tn = A + P + nudge_s;
            double next_chunk = A + P + dt_chunk;            // first chunk of the next window
            if (tn < next_chunk - 50e-6) {
                w.until(tn);
                row[PC_NUDGE] = now_s();
                if (!send_all(s, "N", 1)) { err = "send nudge failed"; send_ok = false; }
            }
        }
    }
    if (send_ok) send_all(s, "Q", 1);
    // wait for the end marker (bounded)
    double t_end = now_s() + 15.0;
    while (!done && now_s() < t_end) Sleep(5);
    if (!done && err.empty()) err = "timeout waiting for end of stream";
    if (usock != INVALID_SOCKET) {
        Sleep(300);                                      // late datagrams still counted
        udp_stop = true;
        urx.join();
        ukeep.join();
        closesocket(usock);
    }
    timeEndPeriod(1);
    if (tx_av) AvRevertMmThreadCharacteristics(tx_av);

    FILETIME c0, e0, k0, u0;
    GetProcessTimes(GetCurrentProcess(), &c0, &e0, &k0, &u0);
    auto ft = [](FILETIME x) { return ((double)(((uint64_t)x.dwHighDateTime << 32) | x.dwLowDateTime)) * 1e-7; };
    double cpu_s = ft(k0) + ft(u0);
    closesocket(s);
    if (gui != INVALID_SOCKET) {                         // end marker for the GUI
        char g[16] = {0};
        uint32_t endm = 0xFFFFFFFFu;
        memcpy(g, &endm, 4);
        sendto(gui, g, 16, 0, (sockaddr*)&gui_addr, sizeof gui_addr);
        closesocket(gui);
    }
    if (!done) rx.detach(); else rx.join();
    if (err.empty() && done) err = rx_err;

    FILE* fp = fopen((out + "_pc.bin").c_str(), "wb");
    fwrite(pc.data(), sizeof(double), pc.size(), fp);
    fclose(fp);
    fp = fopen((out + "_res.bin").c_str(), "wb");
    fwrite(res.data(), 1, res.size(), fp);
    fclose(fp);
    if (usock != INVALID_SOCKET) {
        fp = fopen((out + "_udp.bin").c_str(), "wb");
        fwrite(t_udp.data(), sizeof(double), t_udp.size(), fp);
        fclose(fp);
        fp = fopen((out + "_udpres.bin").c_str(), "wb");
        fwrite(udp_res.data(), 1, udp_res.size(), fp);
        fclose(fp);
    }
    fp = fopen((out + "_order.bin").c_str(), "wb");
    if (!order.empty()) fwrite(order.data(), 4, order.size(), fp);
    fclose(fp);
    fp = fopen((out + "_meta.txt").c_str(), "w");
    fprintf(fp, "bit_sha256=%s\nn_unique=%d\nn_total=%d\nchunk_samples=%d\nfmt=%s\nnudge_us=%g\n"
                "spin_us=%g\nother_spin_us=%g\nprio=%s\nmmcss_tx=%d\nmmcss_rx=%d\nend_seen=%d\nend_processed=%u\nend_errors=%u\ncpu_s=%.6f\n"
                "timer_high_res=%d\nudp_received=%ld\nudp_dupes=%ld\nudp_bad=%ld\nerror=%s\n",
            bit_sha.c_str(), n_unique, n_total, csamp, p24 ? "p24" : "i32", nudge_s * 1e6,
            spin_s * 1e6, other_s * 1e6, prio.c_str(), tx_av ? 1 : 0, rx_mmcss ? 1 : 0, end_seen ? 1 : 0, end_processed, end_errors,
            cpu_s, w.timer ? 1 : 0, (long)udp_count, (long)udp_dupes, (long)udp_bad, err.c_str());
    fclose(fp);
    printf("done: received %zu/%d end=%d err=%s\n", order.size(), n_total, end_seen ? 1 : 0, err.c_str());
    return err.empty() && end_seen ? 0 : 7;
}
