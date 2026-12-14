//! Reading mapped pages ahead of their use.

/// Asks the system to start reading the pages of the mapped `ranges` into
/// memory, so that reading them later waits less for the disk. A hint
/// only: a system that refuses it changes nothing.
#[cfg(windows)]
pub fn will_need(ranges: &[&[u8]]) {
    use windows_sys::Win32::System::Memory::{PrefetchVirtualMemory, WIN32_MEMORY_RANGE_ENTRY};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let entries: Vec<WIN32_MEMORY_RANGE_ENTRY> = ranges
        .iter()
        .filter(|r| !r.is_empty())
        .map(|r| WIN32_MEMORY_RANGE_ENTRY {
            VirtualAddress: r.as_ptr().cast_mut().cast(),
            NumberOfBytes: r.len(),
        })
        .collect();
    if entries.is_empty() {
        return;
    }
    // SAFETY: the entries name memory the borrowed slices hold; the call
    // only reads them.
    unsafe { PrefetchVirtualMemory(GetCurrentProcess(), entries.len(), entries.as_ptr(), 0) };
}

#[cfg(unix)]
pub fn will_need(ranges: &[&[u8]]) {
    // SAFETY: sysconf has no preconditions.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(1) as usize;
    for r in ranges.iter().filter(|r| !r.is_empty()) {
        let start = r.as_ptr() as usize / page * page;
        let len = r.as_ptr() as usize + r.len() - start;
        // SAFETY: the pages hold memory the slice borrows; the advice
        // changes no contents.
        unsafe { libc::madvise(start as *mut libc::c_void, len, libc::MADV_WILLNEED) };
    }
}

#[cfg(not(any(unix, windows)))]
pub fn will_need(_ranges: &[&[u8]]) {}
