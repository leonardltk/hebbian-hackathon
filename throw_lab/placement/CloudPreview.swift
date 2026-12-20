import AppKit

// Display JPEGs supplied by the app. This process never opens a camera.
func readExact(_ length: Int) -> Data? {
    var result = Data()
    while result.count < length {
        let part = FileHandle.standardInput.readData(ofLength: length - result.count)
        if part.isEmpty { return nil }
        result.append(part)
    }
    return result
}

let app = NSApplication.shared
app.setActivationPolicy(.regular)
let window = NSWindow(contentRect: NSRect(x: 80, y: 120, width: 800, height: 450),
                      styleMask: [.titled, .miniaturizable, .resizable],
                      backing: .buffered, defer: false)
window.title = "RUA Cloud - Workspace"
let view = NSImageView(frame: window.contentView!.bounds)
view.imageScaling = .scaleProportionallyUpOrDown
window.contentView = view
window.makeKeyAndOrderFront(nil)
DispatchQueue.global().async {
    while let header = readExact(4) {
        let length = header.reduce(0) { ($0 << 8) | Int($1) }
        guard length <= 16_000_000 else { break }
        if length == 0 {
            DispatchQueue.main.sync { view.image = nil }
            continue
        }
        guard let jpeg = readExact(length) else { break }
        DispatchQueue.main.sync { view.image = NSImage(data: jpeg) }
    }
    DispatchQueue.main.async { NSApplication.shared.terminate(nil) }
}
app.run()
