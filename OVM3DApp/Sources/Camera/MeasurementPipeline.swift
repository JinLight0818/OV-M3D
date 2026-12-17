import ARKit
import CoreImage
import Foundation
import OVM3DCore
import UIKit

private struct MeasurementContext {
    var rawDepth: DepthMap
    var imageSize: PixelSize
    var sensorImageSize: PixelSize
    var intrinsics: CameraIntrinsics
    var frameIndex: Int
}

final class MeasurementPipeline: NSObject, ARSessionDelegate {
    let session = ARSession()
    let depthSource: DepthSource

    var onUpdate: ((FrameUpdate) -> Void)?
    var onStatus: ((CameraStatus) -> Void)?
    var onModels: ((ModelAvailability) -> Void)?
    var onError: ((AlertMessage) -> Void)?

    private let processingQueue = DispatchQueue(
        label: "mn.ovm3d.processing",
        qos: .userInitiated
    )
    private let mailbox = LatestMailbox<ARFrame>()
    private let stateLock = NSLock()
    private var isDraining = false
    private var isPrepared = false
    private var hasStarted = false
    private var hasReportedRunning = false
    private var detector: CoreMLDetector?
    private var depthProvider: DepthProvider?
    private let analyzer = FrameAnalyzer()
    private var frameCounter = 0
    private var lastProcessedTime: TimeInterval = 0
    private var lastCompletionTime: TimeInterval = 0
    private var fpsEMA = 0.0
    private var cachedDepthPreview: CGImage?
    private var latestContext: MeasurementContext?
    private var rulerA: PixelPoint?
    private var rulerB: PixelPoint?
    private var cameraRotation: ImageRotation = .clockwise
    private var mode: MeasurementMode = .both
    private var enabledClasses: [String] = []
    private var calibrationScale: Double = 1
    private var hasCalibration = false
    private var showsDepthPreview = false
    private var processingInterval: TimeInterval = 1.0 / 12.0
    private var lastRuntimeError: String?
    private var lastRuntimeErrorTime: TimeInterval = 0

    override init() {
        // VERIFY-ON-MAC: sceneDepth capability and the actual depthMap pixel format.
        let lidarSupported = ARWorldTrackingConfiguration
            .supportsFrameSemantics(.sceneDepth)
        depthSource = lidarSupported ? .lidar : .monocular
        super.init()
        session.delegate = self
    }

    func prepareModels(preferredClasses: [String]) {
        processingQueue.async { [weak self] in
            guard let self else { return }
            var availability = ModelAvailability()
            var detectorProblem: String?
            var depthProblem: String?
            do {
                let loaded = try CoreMLDetector()
                detector = loaded
                availability.detectorAvailable = true
                availability.classes = loaded.classNames
            } catch {
                detectorProblem = error.localizedDescription
            }
            if depthSource == .monocular {
                do {
                    depthProvider = try CoreMLDepthProvider()
                    availability.depthModelAvailable = true
                } catch {
                    depthProblem = error.localizedDescription
                }
            } else {
                depthProvider = LiDARDepthProvider()
                availability.depthModelAvailable = true
            }
            availability.detectorMessage = detectorProblem
            availability.depthMessage = depthProblem
            let classes = availability.classes
            let requested = preferredClasses.filter { classes.contains($0) }
            let fallback = ["cup", "phone", "laptop"].filter { classes.contains($0) }
            let chosen: [String]
            if !requested.isEmpty {
                chosen = requested
            } else if !fallback.isEmpty {
                chosen = fallback
            } else {
                chosen = Array(classes.prefix(3))
            }
            stateLock.lock()
            enabledClasses = chosen
            stateLock.unlock()
            isPrepared = true
            DispatchQueue.main.async {
                self.onModels?(availability)
            }
        }
    }

    func start() {
        if !Thread.isMainThread {
            DispatchQueue.main.async { [weak self] in self?.start() }
            return
        }
        guard !hasStarted else { return }
        hasStarted = true
        let configuration = ARWorldTrackingConfiguration()
        configuration.worldAlignment = .gravity
        configuration.planeDetection = []
        configuration.environmentTexturing = .none
        if depthSource == .lidar {
            configuration.frameSemantics.insert(.sceneDepth)
        }
        processingQueue.async { [weak self] in
            self?.hasReportedRunning = false
        }
        session.run(configuration, options: [.resetTracking, .removeExistingAnchors])
    }

    func pause() {
        if !Thread.isMainThread {
            DispatchQueue.main.async { [weak self] in self?.pause() }
            return
        }
        session.pause()
        hasStarted = false
        processingQueue.async { [weak self] in
            self?.hasReportedRunning = false
        }
    }

    func setCameraRotation(_ rotation: ImageRotation) {
        stateLock.lock()
        let changed = cameraRotation != rotation
        cameraRotation = rotation
        stateLock.unlock()
        guard changed else { return }
        processingQueue.async { [weak self] in
            self?.resetTrackingLocked()
        }
    }

    func setMode(_ newMode: MeasurementMode) {
        stateLock.lock()
        let changed = mode != newMode
        mode = newMode
        stateLock.unlock()
        if changed {
            processingQueue.async { [weak self] in
                self?.analyzer.reset()
            }
        }
    }

    func setCalibration(scale: Double?) {
        stateLock.lock()
        if let scale, scale.isFinite, scale > 0 {
            calibrationScale = scale
            hasCalibration = true
        } else {
            calibrationScale = 1
            hasCalibration = false
        }
        stateLock.unlock()
    }

    func setDepthPreviewEnabled(_ enabled: Bool) {
        stateLock.lock()
        showsDepthPreview = enabled
        stateLock.unlock()
    }

    func setEnabledClasses(_ classes: [String]) {
        stateLock.lock()
        enabledClasses = classes
        stateLock.unlock()
    }

    func setThermalState(_ state: ProcessInfo.ThermalState) {
        stateLock.lock()
        switch state {
        case .critical:
            processingInterval = 1.0 / 4.0
        case .serious:
            processingInterval = 1.0 / 7.0
        default:
            processingInterval = 1.0 / 12.0
        }
        stateLock.unlock()
    }

    func addRulerPoint(_ point: PixelPoint) {
        stateLock.lock()
        let activeMode = mode
        stateLock.unlock()
        guard activeMode != .object else { return }
        processingQueue.async { [weak self] in
            guard let self else { return }
            if rulerA == nil {
                rulerA = point
            } else if rulerB == nil {
                rulerB = point
            } else {
                rulerA = point
                rulerB = nil
            }
        }
    }

    func undoRuler() {
        processingQueue.async { [weak self] in
            guard let self else { return }
            if rulerB != nil {
                rulerB = nil
            } else {
                rulerA = nil
            }
        }
    }

    func clearRuler() {
        processingQueue.async { [weak self] in
            self?.rulerA = nil
            self?.rulerB = nil
        }
    }

    func predictedDepth(at point: PixelPoint, completion: @escaping (Double?) -> Void) {
        processingQueue.async { [weak self] in
            guard let self, let context = latestContext else {
                DispatchQueue.main.async { completion(nil) }
                return
            }
            let depthPoint = point.scaled(
                from: context.imageSize,
                to: context.rawDepth.size
            )
            let depth: Float?
            if let intrinsics = try? context.intrinsics.scaledForDepth(
                depthWidth: context.rawDepth.width,
                depthHeight: context.rawDepth.height,
                imageWidth: context.imageSize.width,
                imageHeight: context.imageSize.height
            ) {
                _ = intrinsics
                depth = PointDepthSampler.depth(
                    in: context.rawDepth,
                    point: depthPoint,
                    radius: 3
                )
            } else {
                depth = nil
            }
            DispatchQueue.main.async {
                completion(depth.map(Double.init))
            }
        }
    }

    func resetTracking() {
        processingQueue.async { [weak self] in
            self?.resetTrackingLocked()
        }
    }

    private func resetTrackingLocked() {
        analyzer.reset()
        latestContext = nil
        rulerA = nil
        rulerB = nil
        cachedDepthPreview = nil
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        mailbox.put(frame)
        processingQueue.async { [weak self] in
            self?.drainMailbox()
        }
    }

    func sessionWasInterrupted(_ session: ARSession) {
        processingQueue.async { [weak self] in
            self?.hasReportedRunning = false
        }
        DispatchQueue.main.async { [weak self] in
            self?.onStatus?(
                .interrupted("Камер түр зогслоо. Апп руу буцаж ирэхэд хэмжилт үргэлжилнэ.")
            )
        }
    }

    func sessionInterruptionEnded(_ session: ARSession) {
        processingQueue.async { [weak self] in
            self?.resetTrackingLocked()
            self?.hasReportedRunning = false
        }
        DispatchQueue.main.async { [weak self] in
            self?.onStatus?(.starting)
        }
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        let message = "ARKit алдаа: \(error.localizedDescription)"
        DispatchQueue.main.async { [weak self] in
            self?.hasStarted = false
            self?.onStatus?(.failed(message))
        }
    }

    private func drainMailbox() {
        guard !isDraining else { return }
        isDraining = true
        defer { isDraining = false }
        guard let frame = mailbox.take() else { return }
        guard isPrepared else { return }
        let now = ProcessInfo.processInfo.systemUptime
        if lastProcessedTime > 0, now - lastProcessedTime < processingInterval {
            return
        }
        lastProcessedTime = now
        process(frame: frame, startTime: now)

        if !mailbox.isEmpty {
            processingQueue.async { [weak self] in
                self?.drainMailbox()
            }
        }
    }

    private func process(frame: ARFrame, startTime: TimeInterval) {
        let pixelBuffer = frame.capturedImage
        let rawSize = PixelSize(
            width: CVPixelBufferGetWidth(pixelBuffer),
            height: CVPixelBufferGetHeight(pixelBuffer)
        )
        stateLock.lock()
        let rotation = cameraRotation
        let activeMode = mode
        let activeClasses = enabledClasses
        let scale = calibrationScale
        let calibrated = hasCalibration
        let previewEnabled = showsDepthPreview
        stateLock.unlock()

        guard rawSize.isValid,
              let orientedImage = ImageFactory.orientedCGImage(
                from: pixelBuffer,
                rotation: rotation
              ) else {
            return
        }
        let imageSize = PixelSize(
            width: orientedImage.width,
            height: orientedImage.height
        )
        let camera = frame.camera
        guard let rawIntrinsics = try? CameraIntrinsics(
            fx: Double(camera.intrinsics.columns.0.x),
            fy: Double(camera.intrinsics.columns.1.y),
            cx: Double(camera.intrinsics.columns.2.x),
            cy: Double(camera.intrinsics.columns.2.y)
        ), let intrinsics = try? rawIntrinsics.rotated(rotation, sourceSize: rawSize) else {
            return
        }

        guard let depthProvider else { return }
        let rawDepth: DepthMap
        do {
            guard let depth = try depthProvider.depthMap(
                frame: frame,
                orientedImage: orientedImage,
                rotation: rotation
            ) else {
                return
            }
            rawDepth = depth
        } catch {
            reportRuntimeError(error.localizedDescription)
            return
        }

        var detections: [DetectionInput] = []
        if activeMode.usesDetector, let detector {
            do {
                detections = try detector.detect(
                    in: orientedImage,
                    imageSize: imageSize,
                    enabledClasses: activeClasses
                )
            } catch {
                reportRuntimeError(error.localizedDescription)
            }
        }

        frameCounter += 1
        // VERIFY-ON-MAC: device-orientation mapping and ARSCNView crop must agree.
        let sourceID = "\(depthSource.rawValue)|\(rotation.rawValue)|\(imageSize.width)x\(imageSize.height)"
        let frameIndex = frameCounter
        let measurementScale = depthSource == .monocular ? scale : 1
        let measurements = (try? analyzer.analyze(
            detections: detections,
            depth: rawDepth,
            imageSize: imageSize,
            intrinsics: intrinsics,
            depthScale: measurementScale,
            frameIndex: frameIndex,
            sourceID: sourceID,
            mode: activeMode
        )) ?? FrameMeasurements.empty

        latestContext = MeasurementContext(
            rawDepth: rawDepth,
            imageSize: imageSize,
            sensorImageSize: rawSize,
            intrinsics: intrinsics,
            frameIndex: frameIndex
        )
        let ruler = currentRuler(
            rawDepth: rawDepth,
            imageSize: imageSize,
            intrinsics: intrinsics,
            scale: measurementScale,
            frameIndex: frameIndex
        )

        if previewEnabled, frameCounter % 3 == 0 {
            let bytes = DepthColorMap.rgbaBytes(for: rawDepth)
            cachedDepthPreview = ImageFactory.cgImage(
                from: bytes,
                width: rawDepth.width,
                height: rawDepth.height
            )
        }

        let completed = ProcessInfo.processInfo.systemUptime
        let instantaneousFPS: Double
        if lastCompletionTime > 0 {
            instantaneousFPS = 1.0 / max(0.000_001, completed - lastCompletionTime)
        } else {
            instantaneousFPS = 0
        }
        lastCompletionTime = completed
        if instantaneousFPS > 0 {
            fpsEMA = fpsEMA == 0 ? instantaneousFPS : fpsEMA * 0.9 + instantaneousFPS * 0.1
        }

        let update = FrameUpdate(
            frameIndex: frameIndex,
            objects: measurements.objects,
            pairs: measurements.pairs,
            ruler: ruler,
            rulerA: rulerA,
            rulerB: rulerB,
            imageSize: imageSize,
            sensorImageSize: rawSize,
            intrinsics: intrinsics,
            depthFrameIndex: frameIndex,
            mode: activeMode,
            depthSource: depthSource,
            depthDevice: depthProvider.deviceLabel,
            detectorDevice: detector?.deviceLabel ?? "Загваргүй",
            prompts: activeClasses,
            calibrated: depthSource == .lidar ? true : calibrated,
            scale: measurementScale,
            fps: fpsEMA,
            latencyMilliseconds: (completed - startTime) * 1000,
            depthPreview: previewEnabled ? cachedDepthPreview : nil
        )

        let shouldReportRunning = !hasReportedRunning
        hasReportedRunning = true
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            if shouldReportRunning {
                self.onStatus?(.running)
            }
            self.onUpdate?(update)
        }
    }

    private func currentRuler(
        rawDepth: DepthMap,
        imageSize: PixelSize,
        intrinsics: CameraIntrinsics,
        scale: Double,
        frameIndex: Int
    ) -> RulerMeasurement? {
        guard let a = rulerA, let b = rulerB else { return nil }
        guard let measuredDepth = try? rawDepth.scaled(by: scale),
              let depthIntrinsics = try? intrinsics.scaledForDepth(
                depthWidth: measuredDepth.width,
                depthHeight: measuredDepth.height,
                imageWidth: imageSize.width,
                imageHeight: imageSize.height
              ) else {
            return nil
        }
        let depthA = a.scaled(from: imageSize, to: measuredDepth.size)
        let depthB = b.scaled(from: imageSize, to: measuredDepth.size)
        guard let value = RulerMath.measure(
            depth: measuredDepth,
            a: depthA,
            b: depthB,
            intrinsics: depthIntrinsics,
            frameIndex: frameIndex
        ) else {
            return nil
        }
        let first = PointMeasurement(
            u: a.x,
            v: a.y,
            point: value.pair.a.point,
            distanceM: value.pair.a.distanceM
        )
        let second = PointMeasurement(
            u: b.x,
            v: b.y,
            point: value.pair.b.point,
            distanceM: value.pair.b.distanceM
        )
        let pair = PointPair(
            a: first,
            b: second,
            distanceM: value.pair.distanceM,
            deltaX: value.pair.deltaX,
            deltaY: value.pair.deltaY,
            deltaZ: value.pair.deltaZ
        )
        return RulerMeasurement(frameIndex: frameIndex, pair: pair)
    }

    private func reportRuntimeError(_ message: String) {
        let now = ProcessInfo.processInfo.systemUptime
        guard lastRuntimeError != message || now - lastRuntimeErrorTime > 3 else {
            return
        }
        lastRuntimeError = message
        lastRuntimeErrorTime = now
        DispatchQueue.main.async { [weak self] in
            self?.onError?(AlertMessage(title: "Хэмжилтийн алдаа", message: message))
        }
    }
}
