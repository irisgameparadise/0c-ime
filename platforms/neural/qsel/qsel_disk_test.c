/* Tests of the disk-type probe (qsel_disk.c): QSEL_DISK override, the sysfs reader on a fake tree, and that the
 * real probe on this machine answers one of the three values and never crashes on odd paths. */
#include "qsel_disk.c"

#include <assert.h>
#ifdef _WIN32
#include <direct.h>
#define MKDIR(p) _mkdir(p)
#define SETENV(k, v) _putenv_s(k, v)
#define UNSETENV(k) _putenv_s(k, "")
#else
#define MKDIR(p) mkdir(p, 0777)
#define SETENV(k, v) setenv(k, v, 1)
#define UNSETENV(k) unsetenv(k)
#endif

static void check_env(const char *self) {
    SETENV("QSEL_DISK", "ssd");
    assert(qsel_disk_class(self) == QSEL_DISK_SSD);
    SETENV("QSEL_DISK", "HDD");
    assert(qsel_disk_class(self) == QSEL_DISK_HDD);
    SETENV("QSEL_DISK", "unknown");
    assert(qsel_disk_class(self) == QSEL_DISK_UNKNOWN);
    /* the override wins even when the path does not exist or is empty */
    SETENV("QSEL_DISK", "ssd");
    assert(qsel_disk_class("/no/such/file") == QSEL_DISK_SSD);
    assert(qsel_disk_class(NULL) == QSEL_DISK_SSD);
    /* an unusable value is ignored: the probe answers, and a missing path is UNKNOWN */
    SETENV("QSEL_DISK", "fast");
    assert(qsel_disk_class("/no/such/file/at/all") == QSEL_DISK_UNKNOWN);
    UNSETENV("QSEL_DISK");
    assert(qsel_disk_class(NULL) == QSEL_DISK_UNKNOWN);
    assert(qsel_disk_class("") == QSEL_DISK_UNKNOWN);
}

#ifndef _WIN32
static void put(const char *path, const char *text) {
    FILE *f = fopen(path, "w");
    assert(f);
    fputs(text, f);
    fclose(f);
}

static void check_sysfs(const char *root) {
    char p[600];
    snprintf(p, sizeof p, "%s/dev", root), MKDIR(p);
    snprintf(p, sizeof p, "%s/dev/block", root), MKDIR(p);
    /* 8:0 whole disk, rotational */
    snprintf(p, sizeof p, "%s/dev/block/8:0", root), MKDIR(p);
    snprintf(p, sizeof p, "%s/dev/block/8:0/queue", root), MKDIR(p);
    snprintf(p, sizeof p, "%s/dev/block/8:0/queue/rotational", root), put(p, "1\n");
    assert(qsel_disk_sysfs_class(root, 8, 0) == QSEL_DISK_HDD);
    /* 259:0 whole disk, flash */
    snprintf(p, sizeof p, "%s/dev/block/259:0", root), MKDIR(p);
    snprintf(p, sizeof p, "%s/dev/block/259:0/queue", root), MKDIR(p);
    snprintf(p, sizeof p, "%s/dev/block/259:0/queue/rotational", root), put(p, "0\n");
    assert(qsel_disk_sysfs_class(root, 259, 0) == QSEL_DISK_SSD);
    /* 8:1 partition: no queue of its own, the parent (here ../queue) answers */
    snprintf(p, sizeof p, "%s/dev/block/8:1", root), MKDIR(p);
    snprintf(p, sizeof p, "%s/dev/block/queue", root), MKDIR(p);
    snprintf(p, sizeof p, "%s/dev/block/queue/rotational", root), put(p, "0\n");
    assert(qsel_disk_sysfs_class(root, 8, 1) == QSEL_DISK_SSD);
    /* garbage, empty, missing */
    snprintf(p, sizeof p, "%s/dev/block/9:0", root), MKDIR(p);
    snprintf(p, sizeof p, "%s/dev/block/9:0/queue", root), MKDIR(p);
    snprintf(p, sizeof p, "%s/dev/block/9:0/queue/rotational", root), put(p, "maybe\n");
    snprintf(p, sizeof p, "%s/dev/block/10:0", root), MKDIR(p);
    snprintf(p, sizeof p, "%s/dev/block/10:0/queue", root), MKDIR(p);
    snprintf(p, sizeof p, "%s/dev/block/10:0/queue/rotational", root), put(p, "");
    assert(qsel_disk_sysfs_class("/no/such/sys", 8, 0) == QSEL_DISK_UNKNOWN);
    assert(qsel_disk_sysfs_class(root, 77, 7) == QSEL_DISK_UNKNOWN);
    /* garbage with a usable parent answers from the parent: a bad flag file is skipped, not trusted */
    assert(qsel_disk_sysfs_class(root, 10, 0) == QSEL_DISK_SSD);
}
#endif

int main(int argc, char **argv) {
    assert(argc == 2); /* scratch directory for the fake sysfs */
    check_env(argv[0]);
#ifndef _WIN32 /* the fake tree needs ':' in file names */
    check_sysfs(argv[1]);
#endif
    /* the real probe: the executable's own file, a directory, a path with a long name */
    UNSETENV("QSEL_DISK");
    int c = qsel_disk_class(argv[0]);
    assert(c == QSEL_DISK_UNKNOWN || c == QSEL_DISK_SSD || c == QSEL_DISK_HDD);
    c = qsel_disk_class(argv[1]);
    assert(c == QSEL_DISK_UNKNOWN || c == QSEL_DISK_SSD || c == QSEL_DISK_HDD);
    char longp[5000];
    memset(longp, 'a', sizeof longp - 1), longp[sizeof longp - 1] = 0;
    assert(qsel_disk_class(longp) == QSEL_DISK_UNKNOWN);
    printf("qsel_disk_test ok (this machine: %s -> %d, 0 unknown 1 ssd 2 hdd)\n", argv[0], qsel_disk_class(argv[0]));
    return 0;
}
