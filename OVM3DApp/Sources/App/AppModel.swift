import ARKit
import AVFoundation
import Foundation
import OVM3DCore
import SwiftUI
import UIKit

@MainActor
final class AppModel: ObservableObject {
    let pipeline = MeasurementPipeline()

    @Published private(set) var status: CameraStatus = .idle
    @Published private(set) var frame: FrameUpdate?
    @Published private(set) var models = ModelAvailability()
    @Published private(set) var availableClasses: [String] = []
    @Published var selectedClasses: [String] = [] {
        didSet {
            guard oldValue != selectedClasses else { return }
            AppPreferences.save(classes: selectedClasses)
            pipeline.setEnabledClasses(selectedClasses)
        }
    }
    @Published var mode: MeasurementMode = .both {
        didSet { pipeline.setMode(mode) }
    }
    @Published var showDepthPreview = false {
        didSet { pipeline.setDepthPreviewEnabled(showDepthPreview) }
    }
    @Published private(set) var calibrationScale: Double?
    @Published private(set) var calibrationSamples: [CalibrationSample] = []
    @Published private(set) var lastCalibrationErrorPercent: Double?
    @Published var calibrationPrompt: CalibrationPrompt?
    @Published private(set) var calibrationSampleAdded = false
    @Published private(set) var isPickingCalibrationPoint = false
    @Published var isSharing = false
    @Published var shareItems: [Any] = []
    @Published var alert: AlertMessage?
    @Published var isClassPickerPresented = false
    @Published private(set) var isBusyExporting = false
    @Published private(set) var thermalStateText = "Хэвийн"
    @Published private(set) var sessionSnapshots: [SnapshotRecord] = []

    private weak var previewView: ARSCNView?
    private var permissionRequested = false
    private var loadedCalibrationKey: String?
    private var orientationToken: NSObjectProtocol?
    private var thermalToken: NSObjectProtocol?
    private var lastRotation: ImageRotation = .clockwise
    private var started = false
    private var calibrationPurpose: CalibrationPurpose = .monocularTape

    init() {
        configureCallbacks()
        configureOrientation()
        configureThermalState()
        pipeline.prepareModels(
            preferredClasses: AppPreferences.selectedClasses() ?? []
        )
    }

    deinit {
        if let orientationToken {
            NotificationCenter.default.removeObserver(orientationToken)
        }
        if let thermalToken {
            NotificationCenter.default.removeObserver(thermalToken)
        }
        UIDevice.current.endGeneratingDeviceOrientationNotifications()
    }

    private func configureCallbacks() {
        pipeline.onUpdate = { [weak self] update in
            guard let self else { return }
            Task { @MainActor in
                self.apply(update)
            }
        }
        pipeline.onStatus = { [weak self] status in
            Task { @MainActor in
                self?.status = status
            }
        }
        pipeline.onModels = { [weak self] availability in
            Task { @MainActor in
                self?.apply(models: availability)
            }
        }
        pipeline.onError = { [weak self] message in
            Task { @MainActor in
                self?.alert = message
            }
        }
    }

    private func configureOrientation() {
        UIDevice.current.beginGeneratingDeviceOrientationNotifications()
        orientationToken = NotificationCenter.default.addObserver(
            forName: UIDevice.orientationDidChangeNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                self?.updateRotation()
            }
        }
        updateRotation()
    }

    private func updateRotation() {
        let rotation: ImageRotation?
        // VERIFY-ON-MAC: sensor-native landscape-right to interface rotation.
        switch UIDevice.current.orientation {
        case .portrait:
            rotation = .clockwise
        case .portraitUpsideDown:
            rotation = .counterClockwise
        case .landscapeLeft:
            rotation = .upsideDown
        case .landscapeRight:
            rotation = .up
        default:
            rotation = nil
        }
        guard let rotation, rotation != lastRotation else { return }
        lastRotation = rotation
        pipeline.setCameraRotation(rotation)
    }

    private func configureThermalState() {
        updateThermalState()
        thermalToken = NotificationCenter.default.addObserver(
            forName: ProcessInfo.thermalStateDidChangeNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                self?.updateThermalState()
            }
        }
    }

    private func updateThermalState() {
        let state = ProcessInfo.processInfo.thermalState
        switch state {
        case .nominal:
            thermalStateText = "Хэвийн"
        case .fair:
            thermalStateText = "Бага зэрэг дулаан"
        case .serious:
            thermalStateText = "Дулаан — хэмжилт удааширна"
        case .critical:
            thermalStateText = "Хэт халуун — хэмжилт удааширна"
        @unknown default:
            thermalStateText = "Тодорхойгүй"
        }
        pipeline.setThermalState(state)
    }

    func start() {
        guard !started else {
            if AVCaptureDevice.authorizationStatus(for: .video) == .authorized {
                if status != .running {
                    status = .starting
                }
                pipeline.start()
            }
            return
        }
        started = true
        requestCameraAccessIfNeeded()
    }

    private func requestCameraAccessIfNeeded() {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            status = .starting
            pipeline.start()
        case .notDetermined:
            guard !permissionRequested else { return }
            permissionRequested = true
            status = .requestingPermission
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                Task { @MainActor in
                    guard let self else { return }
                    if granted {
                        self.status = .starting
                        self.pipeline.start()
                    } else {
                        self.status = .denied
                    }
                }
            }
        case .denied, .restricted:
            status = .denied
        @unknown default:
            status = .denied
        }
    }

    func setSceneActive(_ active: Bool) {
        if active {
            start()
        } else {
            pipeline.pause()
        }
    }

    func openSettings() {
        guard let url = URL(string: UIApplication.openSettingsURLString) else { return }
        UIApplication.shared.open(url)
    }

    private func apply(models availability: ModelAvailability) {
        models = availability
        availableClasses = availability.classes
        let saved = AppPreferences.selectedClasses() ?? []
        let validSaved = saved.filter { availability.classes.contains($0) }
        let defaultClasses = ["cup", "phone", "laptop"].filter {
            availability.classes.contains($0)
        }
        let chosen: [String]
        if !validSaved.isEmpty {
            chosen = validSaved
        } else if !defaultClasses.isEmpty {
            chosen = defaultClasses
        } else {
            chosen = Array(availability.classes.prefix(3))
        }
        selectedClasses = chosen
        pipeline.setEnabledClasses(chosen)
    }

    private func apply(_ update: FrameUpdate) {
        frame = update
        loadCalibrationProfileIfNeeded(for: update)
        if update.depthSource == .lidar {
            calibrationScale = nil
        }
    }

    private func loadCalibrationProfileIfNeeded(for update: FrameUpdate) {
        guard update.depthSource == .monocular else { return }
        let key = calibrationKey(for: update)
        guard key != loadedCalibrationKey else { return }
        loadedCalibrationKey = key
        if let profile = CalibrationStore.load(key: key) {
            calibrationScale = profile.scale
            pipeline.setCalibration(scale: profile.scale)
        } else {
            calibrationScale = nil
            pipeline.setCalibration(scale: nil)
        }
    }

    private func calibrationKey(for update: FrameUpdate) -> String {
        CalibrationKey.make(
            deviceModel: DeviceIdentity.displayName,
            imageSize: update.sensorImageSize,
            source: DepthSource.monocular.rawValue
        )
    }

    var calibrated: Bool {
        guard let frame else { return false }
        return frame.depthSource == .lidar || calibrationScale != nil
    }

    var showsCalibrationWarning: Bool {
        guard let frame else { return false }
        return frame.depthSource == .monocular
            && models.depthModelAvailable
            && calibrationScale == nil
    }

    var requiresMonocularModel: Bool {
        pipeline.depthSource == .monocular && !models.depthModelAvailable
    }

    var requiresDetectorModel: Bool {
        !models.detectorAvailable
    }

    var isDetectorMissing: Bool {
        models.detectorMessage != nil
    }

    var isDepthMissing: Bool {
        models.depthMessage != nil
    }

    var screenshotAvailable: Bool {
        previewView != nil
    }

    func attachPreview(_ view: ARSCNView) {
        previewView = view
    }

    func handleTap(at location: CGPoint, viewSize: PixelSize) {
        guard let frame, viewSize.isValid else { return }
        guard let mapper = try? AspectFillMapper(
            viewSize: viewSize,
            imageSize: frame.imageSize
        ), let imagePoint = mapper.imagePoint(
            fromView: PixelPoint(x: Double(location.x), y: Double(location.y))
        ) else {
            return
        }
        if isPickingCalibrationPoint {
            isPickingCalibrationPoint = false
            pipeline.predictedDepth(at: imagePoint) { [weak self] depth in
                Task { @MainActor in
                    guard let self else { return }
                    guard let depth else {
                        self.alert = AlertMessage(
                            title: "Гүн олдсонгүй",
                            message: "Тухайн цэг дээр хүчинтэй гүн байхгүй байна. Өөр цэг сонгоно уу."
                        )
                        self.isPickingCalibrationPoint = true
                        return
                    }
                    self.calibrationPrompt = CalibrationPrompt(
                        predictedDepthM: depth,
                        imagePoint: imagePoint,
                        purpose: self.calibrationPurpose
                    )
                    self.calibrationSampleAdded = false
                    self.lastCalibrationErrorPercent = nil
                }
            }
            return
        }
        if frame.mode != .object {
            pipeline.addRulerPoint(imagePoint)
        }
    }

    func beginCalibration() {
        guard let frame else {
            alert = AlertMessage(
                title: "Хэмжилт бэлэн биш",
                message: "Камерын эхний кадрыг хүлээнэ үү."
            )
            return
        }
        guard models.depthModelAvailable else {
            alert = AlertMessage(
                title: "Гүний загвар байхгүй",
                message: models.depthMessage ?? "Гүний загварыг эхлээд нэмнэ үү."
            )
            return
        }
        calibrationPurpose = frame.depthSource == .lidar
            ? .lidarVerification
            : .monocularTape
        calibrationSamples.removeAll()
        lastCalibrationErrorPercent = nil
        calibrationPrompt = nil
        calibrationSampleAdded = false
        isPickingCalibrationPoint = true
    }

    func cancelCalibrationPicking() {
        isPickingCalibrationPoint = false
    }

    func finishCalibration() {
        isPickingCalibrationPoint = false
        calibrationPrompt = nil
        calibrationSampleAdded = false
    }

    func continueCalibration() {
        calibrationPrompt = nil
        calibrationSampleAdded = false
        isPickingCalibrationPoint = true
    }

    func addCalibrationSample(trueDistanceM: Double) {
        guard let prompt = calibrationPrompt,
              trueDistanceM.isFinite, trueDistanceM > 0 else {
            alert = AlertMessage(
                title: "Зай буруу",
                message: "Туузаар хэмжсэн 0-ээс их зайг метрээр оруулна уу."
            )
            return
        }
        let sample = CalibrationSample(
            predictedDepthM: prompt.predictedDepthM,
            trueDistanceM: trueDistanceM
        )
        calibrationSamples.append(sample)
        calibrationSampleAdded = true

        switch prompt.purpose {
        case .monocularTape:
            guard let scale = ScaleCalibration.scale(from: calibrationSamples) else {
                alert = AlertMessage(
                    title: "Калибровк боломжгүй",
                    message: "Хүчинтэй хэмжилт бүртгэгдсэнгүй."
                )
                return
            }
            calibrationScale = scale
            pipeline.setCalibration(scale: scale)
            if let frame {
                let key = calibrationKey(for: frame)
                let profile = CalibrationProfile(
                    deviceKey: key,
                    scale: scale,
                    sampleCount: calibrationSamples.count
                )
                CalibrationStore.save(profile)
                loadedCalibrationKey = key
            }
        case .lidarVerification:
            lastCalibrationErrorPercent =
                (prompt.predictedDepthM - trueDistanceM) / trueDistanceM * 100
        }
    }

    func removeCalibration(key: String? = nil) {
        guard let frame else { return }
        let targetKey = key ?? calibrationKey(for: frame)
        CalibrationStore.remove(key: targetKey)
        calibrationScale = nil
        loadedCalibrationKey = targetKey
        calibrationSamples.removeAll()
        pipeline.setCalibration(scale: nil)
    }

    func undoRuler() {
        pipeline.undoRuler()
    }

    func clearRuler() {
        pipeline.clearRuler()
    }

    func toggleClass(_ name: String) {
        if selectedClasses.contains(name) {
            guard selectedClasses.count > 1 else { return }
            selectedClasses.removeAll { $0 == name }
        } else {
            selectedClasses.append(name)
        }
        selectedClasses = availableClasses.filter { selectedClasses.contains($0) }
    }

    func captureSnapshot() {
        guard let update = frame else {
            alert = AlertMessage(
                title: "Агшин байхгүй",
                message: "Камерын эхний хэмжилтийг хүлээнэ үү."
            )
            return
        }
        guard !isBusyExporting else { return }
        isBusyExporting = true
        let record = makeRecord(from: update)
        let image = SnapshotRenderer.render(
            sceneView: previewView,
            update: update,
            mode: mode,
            showDepthPreview: showDepthPreview
        )
        let directory = AppDirectories.documents
        let stem = SnapshotWriter.filenameTimestamp(Date())
            + "-"
            + String(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(12))

        Task.detached(priority: .userInitiated) {
            do {
                let png = image?.pngData()
                let writer = SnapshotWriter(directory: directory)
                let files = try writer.write(record: record, stem: stem)
                var urls: [URL] = [files.jsonURL]
                if let csvURL = files.csvURL {
                    urls.append(csvURL)
                }
                if let png {
                    let pngURL = files.jsonURL
                        .deletingPathExtension()
                        .appendingPathExtension("png")
                    try AtomicFileWriter.write(png, to: pngURL)
                    urls.append(pngURL)
                }
                await MainActor.run {
                    self.sessionSnapshots.append(record)
                    if self.sessionSnapshots.count > 200 {
                        self.sessionSnapshots.removeFirst(self.sessionSnapshots.count - 200)
                    }
                    self.isBusyExporting = false
                    self.shareItems = urls
                    self.isSharing = true
                }
            } catch {
                await MainActor.run {
                    self.isBusyExporting = false
                    self.alert = AlertMessage(
                        title: "Хадгалалтын алдаа",
                        message: error.localizedDescription
                    )
                }
            }
        }
    }

    func exportSession() {
        guard !isBusyExporting else { return }
        var records = sessionSnapshots
        if let frame {
            let current = makeRecord(from: frame)
            if records.isEmpty {
                records = [current]
            }
        }
        guard !records.isEmpty else {
            alert = AlertMessage(
                title: "Сессиа хоосон",
                message: "Эхлээд дор хаяж нэг агшин хадгална уу."
            )
            return
        }
        isBusyExporting = true
        let document = SessionDocument(
            appVersion: Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "1.0",
            deviceModel: DeviceIdentity.displayName,
            systemVersion: UIDevice.current.systemVersion,
            depthSource: pipeline.depthSource.rawValue,
            calibrated: calibrated,
            calibrationScale: calibrationScale,
            snapshots: records
        )
        let url = AppDirectories.documents.appendingPathComponent(
            "session-\(SnapshotWriter.filenameTimestamp(Date())).json"
        )
        Task.detached(priority: .userInitiated) {
            do {
                try SessionWriter.write(document, to: url)
                await MainActor.run {
                    self.isBusyExporting = false
                    self.shareItems = [url]
                    self.isSharing = true
                }
            } catch {
                await MainActor.run {
                    self.isBusyExporting = false
                    self.alert = AlertMessage(
                        title: "Сессиа экспортлох алдаа",
                        message: error.localizedDescription
                    )
                }
            }
        }
    }

    private func makeRecord(from update: FrameUpdate) -> SnapshotRecord {
        SnapshotRecord(
            timestampUTC: SnapshotTime.now(),
            source: "camera",
            mode: update.depthSource.snapshotMode,
            frameIndex: update.frameIndex,
            objects: update.objects.map { SnapshotObject(measurement: $0) },
            pairs: update.pairs.map { SnapshotPair(pair: $0) },
            rulerMeasurements: update.ruler.map { [SnapshotRuler(ruler: $0)] } ?? [],
            calibrated: update.calibrated,
            intrinsics: SnapshotIntrinsics(camera: update.intrinsics),
            imageSize: [update.imageSize.width, update.imageSize.height],
            prompts: selectedClasses,
            depthDevice: update.depthDevice,
            detectorDevice: update.detectorDevice,
            depthFrameIndex: update.depthFrameIndex,
            depthEveryNFrames: 1,
            scale: update.scale
        )
    }
}
