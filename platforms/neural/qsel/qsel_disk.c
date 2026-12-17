/* Disk-type probe (qsel_disk.h).  Look only at the device the model file lives on.
 *   Linux/Android  st_dev -> /sys/dev/block/<maj>:<min>/queue/rotational (or the parent disk of a partition);
 *                  device-mapper, overlay, network and anything sysfs does not describe -> UNKNOWN.
 *   macOS          no IOKit (one less link dependency); APFS cannot tell a spinning disk -> UNKNOWN unless
 *                  QSEL_DISK says otherwise.
 *   Windows        volume of the file (junctions resolved) -> IOCTL_STORAGE_QUERY_PROPERTY
 *                  StorageDeviceSeekPenaltyProperty; no seek penalty = SSD.  Failure (rights, UNC, removable,
 *                  virtual disks) -> UNKNOWN. */
#if defined(__linux__) || defined(__ANDROID__)
#define _GNU_SOURCE
#endif
#include "qsel_disk.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <winioctl.h>
#define qsel_strcasecmp _stricmp
#else
#include <sys/stat.h>
#include <sys/types.h>
#include <strings.h>
#define qsel_strcasecmp strcasecmp
#endif

static int read_flag(const char *file, int *val) {
    FILE *f = fopen(file, "r");
    if (!f) return 0;
    char buf[16];
    int ok = fgets(buf, sizeof buf, f) != NULL;
    fclose(f);
    if (!ok) return 0;
    if (buf[0] == '0') *val = 0;
    else if (buf[0] == '1') *val = 1;
    else return 0;
    return 1;
}

int qsel_disk_sysfs_class(const char *sysroot, unsigned major, unsigned minor) {
    char p[512];
    int v;
    /* the device itself (a whole disk has queue/) */
    snprintf(p, sizeof p, "%s/dev/block/%u:%u/queue/rotational", sysroot, major, minor);
    if (read_flag(p, &v)) return v ? QSEL_DISK_HDD : QSEL_DISK_SSD;
    /* a partition: /sys/dev/block/M:m is a link to .../<disk>/<part>, whose parent is the disk */
    snprintf(p, sizeof p, "%s/dev/block/%u:%u/../queue/rotational", sysroot, major, minor);
    if (read_flag(p, &v)) return v ? QSEL_DISK_HDD : QSEL_DISK_SSD;
    return QSEL_DISK_UNKNOWN;
}

static int probe(const char *path) {
#if defined(_WIN32)
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, NULL, 0);
    if (n <= 0) return QSEL_DISK_UNKNOWN;
    wchar_t *w = malloc((size_t)n * sizeof *w);
    if (!w) return QSEL_DISK_UNKNOWN;
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, w, n);
    HANDLE f = CreateFileW(w, FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                           OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
    free(w);
    if (f == INVALID_HANDLE_VALUE) return QSEL_DISK_UNKNOWN;
    wchar_t fin[1024];
    DWORD len = GetFinalPathNameByHandleW(f, fin, 1024, VOLUME_NAME_DOS | FILE_NAME_NORMALIZED);
    CloseHandle(f);
    /* expect \\?\X:\... ; UNC (\\?\UNC\...) and anything else is not a local lettered volume */
    if (len < 7 || len >= 1024 || wcsncmp(fin, L"\\\\?\\", 4) != 0 || fin[5] != L':' ||
        !((fin[4] >= L'A' && fin[4] <= L'Z') || (fin[4] >= L'a' && fin[4] <= L'z')))
        return QSEL_DISK_UNKNOWN;
    wchar_t vol[] = {L'\\', L'\\', L'.', L'\\', fin[4], L':', 0};
    HANDLE v = CreateFileW(vol, 0, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING, 0, NULL);
    if (v == INVALID_HANDLE_VALUE) return QSEL_DISK_UNKNOWN;
    STORAGE_PROPERTY_QUERY q;
    memset(&q, 0, sizeof q);
    q.PropertyId = StorageDeviceSeekPenaltyProperty;
    q.QueryType = PropertyStandardQuery;
    DEVICE_SEEK_PENALTY_DESCRIPTOR d;
    memset(&d, 0, sizeof d);
    DWORD got = 0;
    BOOL ok = DeviceIoControl(v, IOCTL_STORAGE_QUERY_PROPERTY, &q, sizeof q, &d, sizeof d, &got, NULL);
    CloseHandle(v);
    if (!ok || got < sizeof d) return QSEL_DISK_UNKNOWN;
    return d.IncursSeekPenalty ? QSEL_DISK_HDD : QSEL_DISK_SSD;
#elif defined(__linux__)
    struct stat st;
    if (stat(path, &st) != 0) return QSEL_DISK_UNKNOWN;
    unsigned maj = (unsigned)((st.st_dev >> 8) & 0xfff) | (unsigned)((st.st_dev >> 32) & ~0xfffULL);
    unsigned min = (unsigned)(st.st_dev & 0xff) | (unsigned)((st.st_dev >> 12) & ~0xffULL);
    if (maj == 0) return QSEL_DISK_UNKNOWN; /* anonymous device: tmpfs, overlay, network, btrfs subvolume... */
    return qsel_disk_sysfs_class("/sys", maj, min);
#else
    (void)path; /* macOS and everything else: cannot tell, stay safe */
    return QSEL_DISK_UNKNOWN;
#endif
}

int qsel_disk_class(const char *path) {
    const char *e = getenv("QSEL_DISK");
    if (e) {
        if (qsel_strcasecmp(e, "ssd") == 0) return QSEL_DISK_SSD;
        if (qsel_strcasecmp(e, "hdd") == 0) return QSEL_DISK_HDD;
        if (qsel_strcasecmp(e, "unknown") == 0) return QSEL_DISK_UNKNOWN;
    }
    if (!path || !*path) return QSEL_DISK_UNKNOWN;
    return probe(path);
}
