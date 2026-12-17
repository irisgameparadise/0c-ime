/* Which kind of disk holds the model file: decides whether the low-rank paths (which read cold rows back
 * from the file at random) may be used.  Only SSD qualifies; HDD and UNKNOWN fall back to the exact tables. */
#ifndef QSEL_DISK_H
#define QSEL_DISK_H

#ifdef __cplusplus
extern "C" {
#endif

enum { QSEL_DISK_UNKNOWN = 0, QSEL_DISK_SSD = 1, QSEL_DISK_HDD = 2 };

/* Classify the device holding `path` (a UTF-8 path to an existing file).  Never fails: whatever cannot be
 * determined is QSEL_DISK_UNKNOWN.  The environment variable QSEL_DISK=ssd|hdd|unknown overrides the probe
 * (an explicit choice by the user, and the switch the tests use); any other value is ignored. */
int qsel_disk_class(const char *path);

/* Linux: rotational flag of block device major:minor under `sysroot` (normally "/sys"), looking at the
 * partition's parent when the device itself has no queue/rotational.  Returns SSD, HDD or UNKNOWN.
 * Exposed so the tests can feed it a fake tree. */
int qsel_disk_sysfs_class(const char *sysroot, unsigned major, unsigned minor);

#ifdef __cplusplus
}
#endif
#endif
