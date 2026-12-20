// The standalone app starts this helper only for an explicitly selected
// external video input. Write JPEG packets to stdout. Never open a microphone.
import AVFoundation
import AppKit
import CoreImage
import Foundation

enum CaptureError: Error {
    case usage, missing, ambiguous, busy, permission, format, noVideo, timestamp, encoding
}

struct Packet: Encodable {
    let index: Int
    let device: String
    let pts_ns: Int64
    let host_ns: Int64
    let unix_ns: Int64
    let bytes: Int
}

final class Capture: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let context = CIContext(options: [.useSoftwareRenderer: true])
    let device: String
    var index = 0

    init(_ id: String) { device = id }

    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput buffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        do {
            let pts = CMSampleBufferGetPresentationTimeStamp(buffer).seconds
            let host = CMClockGetTime(CMClockGetHostTimeClock()).seconds
            let unix = Date().timeIntervalSince1970
            guard pts.isFinite, host.isFinite, pts > 0, host >= pts else {
                throw CaptureError.timestamp
            }
            guard let pixels = CMSampleBufferGetImageBuffer(buffer),
                  CVPixelBufferGetWidth(pixels) == 1920, CVPixelBufferGetHeight(pixels) == 1080,
                  let data = context.jpegRepresentation(
                    of: CIImage(cvPixelBuffer: pixels),
                    colorSpace: CGColorSpaceCreateDeviceRGB(), options: [:])
            else { throw CaptureError.encoding }
            let packet = Packet(
                index: index, device: device,
                pts_ns: Int64(pts * 1e9), host_ns: Int64(host * 1e9),
                unix_ns: Int64(unix * 1e9), bytes: data.count)
            var header = try JSONEncoder().encode(packet)
            header.append(10)
            try FileHandle.standardOutput.write(contentsOf: header)
            try FileHandle.standardOutput.write(contentsOf: data)
            index += 1
        } catch {
            let reason = error as? CaptureError ?? .encoding
            FileHandle.standardError.write(Data("External camera unavailable: \(reason)\n".utf8))
            exit(2)
        }
    }
}

@MainActor
func run(_ selector: String) throws {
    let access = AVCaptureDevice.authorizationStatus(for: .video)
    if access == .denied || access == .restricted { throw CaptureError.permission }
    let matches = AVCaptureDevice.DiscoverySession(
        deviceTypes: [.external], mediaType: .video, position: .unspecified
    ).devices.filter { $0.uniqueID == selector || $0.localizedName == selector }
    guard let camera = matches.first else { throw CaptureError.missing }
    guard matches.count == 1 else { throw CaptureError.ambiguous }
    guard !camera.isInUseByAnotherApplication else { throw CaptureError.busy }
    let format = camera.formats.first {
        let size = CMVideoFormatDescriptionGetDimensions($0.formatDescription)
        return size.width == 1920 && size.height == 1080
            && $0.videoSupportedFrameRateRanges.contains {
                $0.maxFrameRate >= 29.9
            }
    }
    guard let format, let range = format.videoSupportedFrameRateRanges.first(where: {
        $0.maxFrameRate >= 29.9
    }) else {
        throw CaptureError.format
    }
    let session = AVCaptureSession()
    let input = try AVCaptureDeviceInput(device: camera)
    let video = AVCaptureVideoDataOutput()
    let recorder = Capture(camera.uniqueID)
    let queue = DispatchQueue(label: "placement.external.video")
    video.alwaysDiscardsLateVideoFrames = true
    video.setSampleBufferDelegate(recorder, queue: queue)
    session.beginConfiguration()
    guard session.canAddInput(input) else { throw CaptureError.noVideo }
    session.addInput(input)
    guard session.canAddOutput(video) else { throw CaptureError.noVideo }
    session.addOutput(video)
    try camera.lockForConfiguration()
    camera.activeFormat = format
    let timing = range.minFrameRate <= 30.0 && range.maxFrameRate >= 30.0
        ? CMTime(value: 1, timescale: 30) : range.minFrameDuration
    camera.activeVideoMinFrameDuration = timing
    camera.activeVideoMaxFrameDuration = timing
    camera.unlockForConfiguration()
    session.commitConfiguration()
    let preview = CommandLine.arguments.dropFirst(2).first == "--preview"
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
    let rect = NSRect(x: screen.maxX - width - 18, y: screen.maxY - width * 9 / 16 - 50,
                      width: width, height: width * 9 / 16)
    let window = NSWindow(contentRect: rect, styleMask: [.titled,.resizable,.miniaturizable],
                          backing: .buffered, defer: false)
    window.title = "Secondary camera  ·  Astra 6.3"
    window.contentAspectRatio = NSSize(width: 16,height: 9)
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
}

do {
    guard CommandLine.arguments.count == 2 ||
        (CommandLine.arguments.count == 3 && CommandLine.arguments[2] == "--preview")
        else { throw CaptureError.usage }
    try MainActor.assumeIsolated { try run(CommandLine.arguments[1]) }
} catch {
    let reason = error as? CaptureError ?? .noVideo
    FileHandle.standardError.write(Data("External camera unavailable: \(reason)\n".utf8))
    exit(1)
}
