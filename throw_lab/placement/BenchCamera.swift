// Write JPEG packets to stdout for an explicitly selected external video input.
// Discovery never starts capture. This helper never opens a microphone.
import AVFoundation
import AppKit
import CoreImage
import Foundation

enum CaptureError: Error {
    case usage, missing, ambiguous, busy, permission, format, noVideo, timestamp, encoding
}

enum Role: String {
    case wrist, overhead, legacy

    var sizes: [(Int32, Int32)] {
        switch self {
        case .wrist: return [(640, 480)]
        case .overhead: return [(1920, 1080), (1280, 720)]
        case .legacy: return [(1920, 1080)]
        }
    }

    var title: String {
        switch self {
        case .wrist: return "Wrist USB camera"
        case .overhead: return "Overhead USB camera"
        case .legacy: return "Secondary camera  ·  Astra 6.3"
        }
    }
}

struct CameraInfo: Encodable {
    let id: String
    let name: String
}

func externalCameras(usbOnly: Bool) -> [AVCaptureDevice] {
    AVCaptureDevice.DiscoverySession(
        deviceTypes: [.external], mediaType: .video, position: .unspecified
    ).devices.filter {
        // kIOAudioDeviceTransportTypeUSB is the FourCC 'usb '.
        !usbOnly || $0.transportType == 0x75736220
    }
}

struct Packet: Encodable {
    let index: Int
    let device: String
    let pts_ns: Int64
    let host_ns: Int64
    let unix_ns: Int64
    let bytes: Int
}

func nanoseconds(_ time: CMTime) throws -> Int64 {
    guard time.isValid, time.isNumeric, time.epoch == 0 else { throw CaptureError.timestamp }
    let scaled = CMTimeConvertScale(time, timescale: 1_000_000_000, method: .default)
    guard scaled.isValid, scaled.isNumeric, scaled.value > 0 else { throw CaptureError.timestamp }
    return scaled.value
}

final class Capture: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let context = CIContext(options: [.useSoftwareRenderer: true])
    let device: String
    let session: AVCaptureSession
    let width: Int
    let height: Int
    var index = 0
    var lastPTS: Int64 = 0

    init(_ id: String, session: AVCaptureSession, width: Int, height: Int) {
        device = id
        self.session = session
        self.width = width
        self.height = height
    }

    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput buffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        do {
            guard let clock = session.synchronizationClock else { throw CaptureError.timestamp }
            // AVFoundation output PTS uses the session clock. Convert it explicitly
            // to the Mach host clock used by Python time.monotonic_ns() on macOS.
            let pts = try nanoseconds(CMSyncConvertTime(
                CMSampleBufferGetPresentationTimeStamp(buffer), from: clock,
                to: CMClockGetHostTimeClock()))
            let host = try nanoseconds(CMClockGetTime(CMClockGetHostTimeClock()))
            guard pts > lastPTS, host >= pts else { throw CaptureError.timestamp }
            guard let pixels = CMSampleBufferGetImageBuffer(buffer),
                  CVPixelBufferGetWidth(pixels) == width, CVPixelBufferGetHeight(pixels) == height,
                  let data = context.jpegRepresentation(
                    of: CIImage(cvPixelBuffer: pixels),
                    colorSpace: CGColorSpaceCreateDeviceRGB(), options: [:])
            else { throw CaptureError.encoding }
            let packet = Packet(
                index: index, device: device, pts_ns: pts, host_ns: host,
                unix_ns: Int64(Date().timeIntervalSince1970 * 1e9), bytes: data.count)
            var header = try JSONEncoder().encode(packet)
            header.append(10)
            try FileHandle.standardOutput.write(contentsOf: header)
            try FileHandle.standardOutput.write(contentsOf: data)
            lastPTS = pts
            index += 1
        } catch {
            let reason = error as? CaptureError ?? .encoding
            FileHandle.standardError.write(Data("External camera unavailable: \(reason)\n".utf8))
            exit(2)
        }
    }
}

@MainActor
func run(_ selector: String, role: Role, preview: Bool) throws {
    // Resolve selectors before constructing an input or asking for camera access.
    let matches = externalCameras(usbOnly: role != .legacy).filter {
        $0.uniqueID == selector || (role == .legacy && $0.localizedName == selector)
    }
    guard let camera = matches.first else { throw CaptureError.missing }
    guard matches.count == 1 else { throw CaptureError.ambiguous }
    let access = AVCaptureDevice.authorizationStatus(for: .video)
    if access == .denied || access == .restricted { throw CaptureError.permission }
    guard !camera.isInUseByAnotherApplication else { throw CaptureError.busy }
    var selected: AVCaptureDevice.Format?
    for (width, height) in role.sizes {
        selected = camera.formats.first {
            let size = CMVideoFormatDescriptionGetDimensions($0.formatDescription)
            return size.width == width && size.height == height
                && $0.videoSupportedFrameRateRanges.contains {
                    $0.minFrameRate <= 30 && $0.maxFrameRate >= 30
                }
        }
        if selected != nil { break }
    }
    guard let format = selected else { throw CaptureError.format }
    let size = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
    let session = AVCaptureSession()
    let input = try AVCaptureDeviceInput(device: camera)
    let video = AVCaptureVideoDataOutput()
    let recorder = Capture(camera.uniqueID, session: session,
                           width: Int(size.width), height: Int(size.height))
    let queue = DispatchQueue(label: "placement.external.\(role.rawValue)")
    video.alwaysDiscardsLateVideoFrames = true
    // Request only pixel layout. Keep the native frame dimensions and full image.
    video.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
    video.setSampleBufferDelegate(recorder, queue: queue)
    session.beginConfiguration()
    guard session.canAddInput(input) else { throw CaptureError.noVideo }
    session.addInput(input)
    guard session.canAddOutput(video) else { throw CaptureError.noVideo }
    session.addOutput(video)
    try camera.lockForConfiguration()
    camera.activeFormat = format
    let timing = CMTime(value: 1, timescale: 30)
    camera.activeVideoMinFrameDuration = timing
    camera.activeVideoMaxFrameDuration = timing
    camera.unlockForConfiguration()
    session.commitConfiguration()
    if !preview {
        session.startRunning()
        defer { session.stopRunning() }
        withExtendedLifetime(recorder) { _ = FileHandle.standardInput.readDataToEndOfFile() }
        return
    }
    // The preview and the application consume the same external camera session.
    let app = NSApplication.shared
    app.setActivationPolicy(.accessory)
    let screen = NSScreen.main?.visibleFrame ?? NSRect(x: 0,y: 0,width: 1280,height: 800)
    let width = min(740,screen.width * 0.48)
    let ratio = CGFloat(size.height) / CGFloat(size.width)
    let x = role == .wrist ? screen.minX + 18 : screen.maxX - width - 18
    let rect = NSRect(x: x, y: screen.maxY - width * ratio - 50,
                      width: width, height: width * ratio)
    let window = NSWindow(contentRect: rect, styleMask: [.titled,.resizable,.miniaturizable],
                          backing: .buffered, defer: false)
    window.title = role.title
    window.contentAspectRatio = NSSize(width: Int(size.width),height: Int(size.height))
    let previewLayer = AVCaptureVideoPreviewLayer(session: session)
    previewLayer.videoGravity = .resizeAspect
    window.contentView?.wantsLayer = true
    window.contentView?.layer = previewLayer
    window.orderFrontRegardless()
    session.startRunning()
    DispatchQueue.global().async {
        _ = FileHandle.standardInput.readDataToEndOfFile()
        DispatchQueue.main.async { NSApplication.shared.terminate(nil) }
    }
    withExtendedLifetime((recorder, window)) { app.run() }
    session.stopRunning()
}

do {
    let args = Array(CommandLine.arguments.dropFirst())
    if args == ["--list"] {
        let cameras = externalCameras(usbOnly: true).map {
            CameraInfo(id: $0.uniqueID, name: $0.localizedName)
        }
        var data = try JSONEncoder().encode(cameras)
        data.append(10)
        try FileHandle.standardOutput.write(contentsOf: data)
    } else {
        guard let selector = args.first, !selector.isEmpty, !selector.hasPrefix("--")
            else { throw CaptureError.usage }
        let role: Role
        let preview: Bool
        switch Array(args.dropFirst()) {
        case []: role = .legacy; preview = false
        case ["--preview"]: role = .legacy; preview = true
        case ["--wrist"]: role = .wrist; preview = false
        case ["--wrist", "--preview"]: role = .wrist; preview = true
        case ["--overhead"]: role = .overhead; preview = false
        case ["--overhead", "--preview"]: role = .overhead; preview = true
        default: throw CaptureError.usage
        }
        try MainActor.assumeIsolated { try run(selector, role: role, preview: preview) }
    }
} catch {
    let reason = error as? CaptureError ?? .noVideo
    FileHandle.standardError.write(Data("External camera unavailable: \(reason)\n".utf8))
    exit(1)
}
