// Host-only probe of absolute-release accuracy on this PC (no board involved).
// usage: timer_probe <method: sleep|hrtimer> <spin_us> <normal|high|mmcss> <period_us> <n> <out.bin>
// Writes n doubles: lateness (s) of each release vs its absolute target T0 + k*period.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <mmsystem.h>
#include <avrt.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif

static double fq;
static double now_s() { LARGE_INTEGER t; QueryPerformanceCounter(&t); return (double)t.QuadPart / fq; }

int main(int argc, char** argv) {
    if (argc != 7) { fprintf(stderr, "usage\n"); return 2; }
    std::string method = argv[1];
    double spin = atof(argv[2]) * 1e-6, period = atof(argv[4]) * 1e-6;
    std::string pr = argv[3];
    bool high = pr == "high" || pr == "mmcss";
    int n = atoi(argv[5]);
    LARGE_INTEGER f; QueryPerformanceFrequency(&f); fq = (double)f.QuadPart;
    if (high) { SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
                SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST); }
    HANDLE av = nullptr; DWORD avi = 0;
    if (pr == "mmcss") av = AvSetMmThreadCharacteristicsW(L"Pro Audio", &avi);   // OS-throttled class
    timeBeginPeriod(1);
    HANDLE tm = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    std::vector<double> late(n);
    double T0 = now_s() + 0.5;
    for (int k = 0; k < n; ++k) {
        double target = T0 + k * period;
        double rem = target - now_s() - spin;
        if (rem > 0) {
            if (method == "hrtimer" && tm) {
                LARGE_INTEGER due; due.QuadPart = -(LONGLONG)(rem * 1e7);
                SetWaitableTimer(tm, &due, 0, nullptr, nullptr, FALSE);
                WaitForSingleObject(tm, INFINITE);
            } else {
                Sleep((DWORD)(rem * 1e3));
            }
        }
        while (now_s() < target) YieldProcessor();
        late[k] = now_s() - target;
    }
    timeEndPeriod(1);
    if (av) AvRevertMmThreadCharacteristics(av);
    FILETIME c, e, kt, ut; GetProcessTimes(GetCurrentProcess(), &c, &e, &kt, &ut);
    auto ft = [](FILETIME x) { return ((double)(((unsigned long long)x.dwHighDateTime << 32) | x.dwLowDateTime)) * 1e-7; };
    FILE* fp = fopen(argv[6], "wb"); fwrite(late.data(), 8, n, fp); fclose(fp);
    printf("cpu_s=%.3f wall_s=%.3f timer=%d mmcss=%d\n", ft(kt) + ft(ut), n * period + 0.5, tm ? 1 : 0, av ? 1 : 0);
    return 0;
}
