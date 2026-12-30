#ifndef A7R4_PB_FOCUS_H
#define A7R4_PB_FOCUS_H

/* A7R4 (FW 1.20) playback AF focus point overlay — hooks & notifications
 * provided for a7r4_pbctx.c (which owns play_single GOT and ViewSinglePb). */
void *a7r4_pb_focus_inject_exif(void *exif_buf);
void  a7r4_pb_focus_on_play_single(void);
/* kind: 1 = open, 2 = ev/act, 3 = exit/dtor, 4 = close */
void  a7r4_pb_focus_on_vspb(int kind, void *self);



/* --- Playback AF focus-point reticle API --- */
/* Install / remove atomic hooks for Playback AF Focus Point Display.
 * Hooks libmpr FeaCore::SendCallback and libObj EnterStillPb/ExitStillPb GOTs. */
int  a7r4_pb_focus_install(void);
void a7r4_pb_focus_remove(void);

/* Reticle style mode: 0 = off, 1 = small plain frame, 2 = large brackets + dot. */
void a7r4_pb_focus_set_mode(int mode);
int  a7r4_pb_focus_get_mode(void);

/* Compatibility wrappers: enable maps to the large style. */
void a7r4_pb_focus_set_enabled(int enable);
int  a7r4_pb_focus_get_enabled(void);

/* Worker-thread tick (safe for logging and OSD reticle updates). */
void a7r4_pb_focus_tick(int md3_open);

/* Forwarded from ViewBaseProduct::UserGetLayoutMode(dev == 2) hook. */
void a7r4_pb_focus_on_disp_mode(int mode);

/* Lock-free visibility check safe to call from GPU ioctl hook. */
int  a7r4_pb_focus_allow_stamp(void);

/* Context query for gesture module: 1 = single-photo playback, not enlarged. */
int  a7r4_pb_focus_in_playback(void);

/* Context query for gesture module: 1 = enlarged playback (ViewZoomPb) active. */
int  a7r4_pb_focus_in_enlarge(void);

/* Context query for gesture module: 1 = collapsed burst group cover (type == 2). */
int  a7r4_pb_focus_in_group_cover(void);

/* Context query for gesture module: 1 = inside an expanded burst group (type == 3). */
int  a7r4_pb_focus_in_group_inside(void);

#endif