//! Android ADPF (`APerformanceHintSession`) and prime-core CPU affinity for
//! `gcemu-dev`.
#![allow(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::{CStr, c_int, c_void};
use std::fs;
use std::ptr;
use std::time::Duration;

enum APerformanceHintManager {}
enum APerformanceHintSession {}

type GetManagerFn = unsafe extern "C" fn() -> *mut APerformanceHintManager;
type CreateSessionFn = unsafe extern "C" fn(
    *mut APerformanceHintManager,
    *const i32,
    usize,
    i64,
) -> *mut APerformanceHintSession;
type ReportActualFn = unsafe extern "C" fn(*mut APerformanceHintSession, i64) -> c_int;
type CloseSessionFn = unsafe extern "C" fn(*mut APerformanceHintSession);

struct AdpfApi {
    get_manager: GetManagerFn,
    create_session: CreateSessionFn,
    report_actual: ReportActualFn,
    close_session: CloseSessionFn,
    _lib: *mut c_void,
}

impl AdpfApi {
    fn load() -> Option<Self> {
        // SAFETY: Opens Android's system `libandroid.so` (or falls back to `RTLD_DEFAULT`) to
        // dynamically resolve API 33+ ADPF entry points while staying compatible with API 30+.
        let lib = unsafe {
            let handle =
                libc::dlopen(c"libandroid.so".as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL);
            if handle.is_null() { libc::RTLD_DEFAULT } else { handle }
        };

        let resolve = |name: &'static CStr| -> *mut c_void {
            // SAFETY: `name` is a valid NUL-terminated NDK symbol name.
            let p = unsafe { libc::dlsym(lib, name.as_ptr()) };
            if !p.is_null() || lib == libc::RTLD_DEFAULT {
                p
            } else {
                // SAFETY: Fallback lookup in the global symbol table.
                unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr()) }
            }
        };

        let get_manager_p = resolve(c"APerformanceHint_getManager");
        let create_session_p = resolve(c"APerformanceHint_createSession");
        let report_actual_p = resolve(c"APerformanceHint_reportActualWorkDuration");
        let close_session_p = resolve(c"APerformanceHint_closeSession");
        if get_manager_p.is_null()
            || create_session_p.is_null()
            || report_actual_p.is_null()
            || close_session_p.is_null()
        {
            if !lib.is_null() && lib != libc::RTLD_DEFAULT {
                // SAFETY: `lib` was returned by `dlopen` above and is not retained.
                unsafe { libc::dlclose(lib) };
            }
            return None;
        }

        // SAFETY: Each symbol was resolved by its frozen Android NDK C ABI name and verified
        // non-null above.
        unsafe {
            Some(Self {
                get_manager: std::mem::transmute::<*mut c_void, GetManagerFn>(get_manager_p),
                create_session: std::mem::transmute::<*mut c_void, CreateSessionFn>(
                    create_session_p,
                ),
                report_actual: std::mem::transmute::<*mut c_void, ReportActualFn>(report_actual_p),
                close_session: std::mem::transmute::<*mut c_void, CloseSessionFn>(close_session_p),
                _lib: lib,
            })
        }
    }
}

impl Drop for AdpfApi {
    fn drop(&mut self) {
        if !self._lib.is_null() && self._lib != libc::RTLD_DEFAULT {
            // SAFETY: Closed only after `AndroidPerfSession::drop` has closed any active session.
            unsafe { libc::dlclose(self._lib) };
        }
    }
}

pub(crate) struct AndroidPerfSession {
    session: *mut APerformanceHintSession,
    api: Option<AdpfApi>,
}

impl AndroidPerfSession {
    pub(crate) fn enter_prime(
        target_duration_ns: i64,
        extra_tid: Option<i32>,
        quiet: bool,
    ) -> Self {
        let tid = current_tid();
        let (prime_cpus, metric_label) = discover_prime_cpus();
        let pinned = pin_current_thread(&prime_cpus);
        // SAFETY: Adjusts only the calling thread's scheduler nice value (best-effort).
        unsafe {
            let _ = libc::setpriority(libc::PRIO_PROCESS, 0, -4);
        }

        let target_ns = target_duration_ns.max(1_000_000);
        let mut api = AdpfApi::load();
        let mut session = ptr::null_mut();
        let mut tids = Vec::with_capacity(2);
        tids.push(tid);
        if let Some(etid) = extra_tid
            && etid > 0
            && etid != tid
        {
            tids.push(etid);
        }
        if let Some(ref loaded) = api {
            // SAFETY: Returns the process-wide ADPF manager handle or null.
            let mgr = unsafe { (loaded.get_manager)() };
            if !mgr.is_null() {
                // SAFETY: `mgr` is non-null and `tids` holds valid thread ids in this process.
                session =
                    unsafe { (loaded.create_session)(mgr, tids.as_ptr(), tids.len(), target_ns) };
            }
        }
        if session.is_null() {
            api = None;
        }
        if !quiet {
            eprintln!(
                "[gcemu-dev] android perf: tids={tids:?} pinned={pinned} prime_cpus={prime_cpus:?} ({metric_label}) target_ns={target_ns} adpf={}",
                !session.is_null()
            );
        }
        Self { session, api }
    }

    #[inline]
    pub(crate) fn report_frame_work(&self, work: Duration) {
        if let Some(ref api) = self.api
            && !self.session.is_null()
        {
            let nanos = work.as_nanos().clamp(1_000_000, 1_000_000_000) as i64;
            // SAFETY: `self.session` is live and `nanos` is strictly positive.
            unsafe {
                let _ = (api.report_actual)(self.session, nanos);
            }
        }
    }
}

impl Drop for AndroidPerfSession {
    fn drop(&mut self) {
        if let Some(ref api) = self.api
            && !self.session.is_null()
        {
            // SAFETY: Closes the session returned by `APerformanceHint_createSession` once.
            unsafe { (api.close_session)(self.session) };
            self.session = ptr::null_mut();
        }
    }
}

fn current_tid() -> i32 {
    // SAFETY: `SYS_gettid` returns the calling thread's TID.
    unsafe { libc::syscall(libc::SYS_gettid) as i32 }
}

fn online_cpu_count() -> usize {
    // SAFETY: Queries a read-only kernel constant.
    let n = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_CONF) };
    usize::try_from(n).ok().filter(|&v| v > 0).unwrap_or(1).min(128)
}

fn read_sysfs_u64(path: &str) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()
}

fn discover_prime_cpus() -> (Vec<usize>, String) {
    let ncpus = online_cpu_count();

    let mut caps: Vec<(usize, u64)> = Vec::new();
    for cpu in 0..ncpus {
        if let Some(cap) = read_sysfs_u64(&format!("/sys/devices/system/cpu/cpu{cpu}/cpu_capacity"))
        {
            caps.push((cpu, cap));
        }
    }
    if let Some(&(_, max_cap)) = caps.iter().max_by_key(|&&(_, c)| c)
        && caps.iter().any(|&(_, c)| c < max_cap)
    {
        let prime: Vec<usize> =
            caps.into_iter().filter_map(|(cpu, c)| (c == max_cap).then_some(cpu)).collect();
        return (prime, format!("cap={max_cap}"));
    }

    let mut freqs: Vec<(usize, u64)> = Vec::new();
    for cpu in 0..ncpus {
        if let Some(khz) =
            read_sysfs_u64(&format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq"))
        {
            freqs.push((cpu, khz));
        }
    }
    if let Some(&(_, max_khz)) = freqs.iter().max_by_key(|&&(_, f)| f)
        && freqs.iter().any(|&(_, f)| f < max_khz)
    {
        let prime: Vec<usize> =
            freqs.into_iter().filter_map(|(cpu, f)| (f == max_khz).then_some(cpu)).collect();
        return (prime, format!("max={max_khz} kHz"));
    }

    if ncpus >= 8 {
        return (vec![ncpus - 1], format!("fallback_top_of_{ncpus}"));
    }

    (Vec::new(), format!("homogeneous_{ncpus}"))
}

fn pin_current_thread(cpus: &[usize]) -> bool {
    if cpus.is_empty() {
        return false;
    }
    // SAFETY: Zero-initializes `cpu_set_t`, sets valid CPU indices `< CPU_SETSIZE`, and pins
    // the calling thread via `sched_setaffinity(0, ...)`.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        let mut any = false;
        for &cpu in cpus {
            if cpu < libc::CPU_SETSIZE {
                libc::CPU_SET(cpu, &mut set);
                any = true;
            }
        }
        if !any {
            return false;
        }
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &raw const set) == 0
    }
}
