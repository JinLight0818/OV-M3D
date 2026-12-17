import OVM3DCore
import SwiftUI
import UIKit

struct ContentView: View {
    @ObservedObject var model: AppModel
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            CameraPreviewView(session: model.pipeline.session) { view in
                model.attachPreview(view)
            }
            .ignoresSafeArea()

            GeometryReader { proxy in
                let viewSize = PixelSize(
                    width: Int(proxy.size.width.rounded()),
                    height: Int(proxy.size.height.rounded())
                )
                ZStack(alignment: .topLeading) {
                    if let frame = model.frame,
                       let mapper = try? AspectFillMapper(
                        viewSize: viewSize,
                        imageSize: frame.imageSize
                       ) {
                        MeasurementOverlay(
                            update: frame,
                            mapper: mapper,
                            mode: model.mode,
                            showDepthPreview: model.showDepthPreview
                        )
                    }
                    Color.clear
                        .contentShape(Rectangle())
                        .gesture(
                            DragGesture(minimumDistance: 0, coordinateSpace: .local)
                                .onEnded { value in
                                    model.handleTap(at: value.location, viewSize: viewSize)
                                }
                        )
                }
            }
            .ignoresSafeArea()

            VStack(spacing: 8) {
                topHUD
                modelBanners
                Spacer(minLength: 4)
                if model.isPickingCalibrationPoint {
                    calibrationPickingBanner
                }
                if model.status.showsCard {
                    StatusCard(model: model)
                }
                controls
            }
            .padding(.horizontal, 12)
            .padding(.top, 8)
            .padding(.bottom, 8)

            if model.isBusyExporting {
                VStack(spacing: 10) {
                    ProgressView()
                        .tint(.white)
                    Text("Хадгалж байна…")
                        .font(.callout.weight(.medium))
                }
                .padding(20)
                .background(.black.opacity(0.78), in: RoundedRectangle(cornerRadius: 14))
                .foregroundStyle(.white)
            }
        }
        .preferredColorScheme(.dark)
        .statusBarHidden(true)
        .onAppear {
            model.start()
        }
        .onChange(of: scenePhase) { phase in
            model.setSceneActive(phase == .active)
        }
        .sheet(item: $model.calibrationPrompt) { prompt in
            CalibrationSheet(model: model, prompt: prompt)
                .presentationDetents([.medium, .large])
        }
        .sheet(isPresented: $model.isSharing, onDismiss: {
            model.shareItems = []
        }) {
            ShareSheet(items: model.shareItems)
        }
        .sheet(isPresented: $model.isClassPickerPresented) {
            ClassPickerSheet(model: model)
                .presentationDetents([.medium])
        }
        .alert(item: $model.alert) { alert in
            Alert(
                title: Text(alert.title),
                message: Text(alert.message),
                dismissButton: .default(Text("Ойлголоо"))
            )
        }
    }

    private var topHUD: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline) {
                VStack(alignment: .leading, spacing: 1) {
                    Text("OV-M3D")
                        .font(.headline.weight(.heavy))
                        .tracking(0.5)
                    Text("Орон зайн хэмжилт")
                        .font(.caption2)
                        .foregroundStyle(.white.opacity(0.7))
                }
                Spacer()
                if let frame = model.frame {
                    HUDValue(
                        title: "Хурд",
                        value: String(format: "%.1f fps", frame.fps)
                    )
                    HUDValue(
                        title: "Хоцрол",
                        value: String(format: "%.0f мс", frame.latencyMilliseconds)
                    )
                }
            }
            if let frame = model.frame {
                HStack(spacing: 6) {
                    chip(
                        text: frame.depthSource == .lidar ? "LiDAR" : "Монокуляр",
                        color: frame.depthSource == .lidar ? .green : .orange
                    )
                    chip(
                        text: model.calibrated ? "Калибровк бэлэн" : "Калибровкгүй",
                        color: model.calibrated ? .green : .orange
                    )
                    chip(text: "Халалт: \(model.thermalStateText)", color: .white)
                }
            } else {
                Text(model.status == .running ? "Хэмжилт бэлтгэж байна…" : "Камер хүлээж байна")
                    .font(.caption)
                    .foregroundStyle(.white.opacity(0.75))
            }
        }
        .padding(10)
        .background(.black.opacity(0.52), in: RoundedRectangle(cornerRadius: 12))
    }

    @ViewBuilder
    private var modelBanners: some View {
        if model.showsCalibrationWarning {
            Button {
                model.beginCalibration()
            } label: {
                HStack(spacing: 8) {
                    Image(systemName: "exclamationmark.triangle.fill")
                    Text("Масштаб тохируулаагүй — туузаар зай тохируулна уу")
                        .font(.caption.weight(.semibold))
                        .multilineTextAlignment(.leading)
                    Spacer(minLength: 0)
                    Image(systemName: "chevron.right")
                }
                .foregroundStyle(.black)
                .padding(10)
                .background(.orange, in: RoundedRectangle(cornerRadius: 10))
            }
            .buttonStyle(.plain)
        }
        if let message = model.models.depthMessage {
            ModelBanner(title: "Гүний загваргүй", message: message, color: .red)
        }
        if let message = model.models.detectorMessage {
            ModelBanner(title: "Танигчгүй", message: message, color: .orange)
        }
    }

    private var calibrationPickingBanner: some View {
        HStack(spacing: 8) {
            Image(systemName: "scope")
            Text("Калибровк: хэмжих цэг дээр дарна уу")
                .font(.caption.weight(.semibold))
            Spacer()
            Button("Болих") {
                model.cancelCalibrationPicking()
            }
            .font(.caption.weight(.bold))
        }
        .foregroundStyle(.black)
        .padding(10)
        .background(.yellow, in: RoundedRectangle(cornerRadius: 10))
    }

    private var controls: some View {
        VStack(spacing: 9) {
            if model.mode != .object, let frame = model.frame {
                rulerStatus(frame)
            }
            HStack(spacing: 7) {
                toolButton(
                    title: "Гүн",
                    systemImage: model.showDepthPreview ? "eye.fill" : "eye",
                    active: model.showDepthPreview
                ) {
                    model.showDepthPreview.toggle()
                }
                toolButton(
                    title: "Зай",
                    systemImage: "ruler",
                    active: false
                ) {
                    model.beginCalibration()
                }
                toolButton(
                    title: "Ангилал",
                    systemImage: "list.bullet",
                    active: false
                ) {
                    model.isClassPickerPresented = true
                }
                toolButton(
                    title: "Агшин",
                    systemImage: "camera.fill",
                    active: false
                ) {
                    model.captureSnapshot()
                }
                toolButton(
                    title: "Сессиа",
                    systemImage: "square.and.arrow.up",
                    active: false
                ) {
                    model.exportSession()
                }
            }
            Picker("Горим", selection: $model.mode) {
                Text("Объект").tag(MeasurementMode.object)
                Text("Шугаман").tag(MeasurementMode.ruler)
                Text("Хоёулаа").tag(MeasurementMode.both)
            }
            .pickerStyle(.segmented)
        }
        .padding(10)
        .background(.black.opacity(0.60), in: RoundedRectangle(cornerRadius: 16))
        .overlay(
            RoundedRectangle(cornerRadius: 16)
                .stroke(.white.opacity(0.12), lineWidth: 1)
        )
        .opacity(model.status == .denied ? 0.45 : 1)
        .disabled(model.status == .denied)
    }

    private func rulerStatus(_ frame: FrameUpdate) -> some View {
        HStack(spacing: 8) {
            Image(systemName: "ruler")
                .foregroundStyle(.yellow)
            if let ruler = frame.ruler {
                Text("\(MongolianLabels.meters(ruler.pair.distanceM)) / \(MongolianLabels.centimeters(ruler.pair.distanceM * 100))")
                    .font(.caption.monospacedDigit().weight(.bold))
                Text("ΔX \(MongolianLabels.delta(ruler.pair.deltaX)) · ΔY \(MongolianLabels.delta(ruler.pair.deltaY)) · ΔZ \(MongolianLabels.delta(ruler.pair.deltaZ))")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.white.opacity(0.75))
                    .lineLimit(1)
                    .minimumScaleFactor(0.7)
            } else if frame.rulerA == nil {
                Text("Шугаманы A цэгээ дарна уу")
                    .font(.caption)
            } else {
                Text("Шугаманы B цэгээ дарна уу")
                    .font(.caption)
            }
            Spacer(minLength: 0)
            if frame.rulerA != nil {
                Button("Буцаах") {
                    model.undoRuler()
                }
                .font(.caption2.weight(.semibold))
                Button("Арилгах") {
                    model.clearRuler()
                }
                .font(.caption2.weight(.semibold))
            }
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 6)
        .background(.white.opacity(0.08), in: RoundedRectangle(cornerRadius: 8))
    }

    private func toolButton(
        title: String,
        systemImage: String,
        active: Bool,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            VStack(spacing: 4) {
                Image(systemName: systemImage)
                    .font(.system(size: 17, weight: .semibold))
                Text(title)
                    .font(.caption2.weight(.medium))
            }
            .frame(maxWidth: .infinity, minHeight: 50)
            .foregroundStyle(active ? Color.black : Color.white)
            .background(
                active ? Color.yellow : Color.white.opacity(0.12),
                in: RoundedRectangle(cornerRadius: 9)
            )
        }
        .buttonStyle(.plain)
        .disabled(model.frame == nil || model.isBusyExporting)
        .opacity(model.frame == nil ? 0.55 : 1)
    }

    private func chip(text: String, color: Color) -> some View {
        Text(text)
            .font(.caption2.weight(.semibold))
            .lineLimit(1)
            .padding(.horizontal, 6)
            .padding(.vertical, 3)
            .background(color.opacity(0.22), in: Capsule())
            .foregroundStyle(color)
    }
}

private struct HUDValue: View {
    let title: String
    let value: String

    var body: some View {
        VStack(alignment: .trailing, spacing: 0) {
            Text(title)
                .font(.system(size: 9))
                .foregroundStyle(.white.opacity(0.6))
            Text(value)
                .font(.caption2.monospacedDigit().weight(.semibold))
        }
    }
}

private struct ModelBanner: View {
    let title: String
    let message: String
    let color: Color

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title)
                .font(.caption.weight(.bold))
            Text(message)
                .font(.caption2)
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .foregroundStyle(.white)
        .padding(9)
        .background(color.opacity(0.82), in: RoundedRectangle(cornerRadius: 10))
    }
}

private struct StatusCard: View {
    @ObservedObject var model: AppModel

    var body: some View {
        VStack(spacing: 10) {
            if model.status == .requestingPermission {
                ProgressView()
                    .tint(.white)
            } else {
                Image(systemName: iconName)
                    .font(.system(size: 28, weight: .medium))
            }
            Text(model.status.title)
                .font(.headline)
            Text(model.status.message)
                .font(.callout)
                .multilineTextAlignment(.center)
                .foregroundStyle(.white.opacity(0.8))
            if model.status == .denied {
                Button("Тохиргоог нээх") {
                    model.openSettings()
                }
                .buttonStyle(.borderedProminent)
            }
            if case .failed = model.status {
                Button("Дахин оролдох") {
                    model.start()
                }
                .buttonStyle(.borderedProminent)
            }
        }
        .padding(20)
        .frame(maxWidth: 320)
        .background(.black.opacity(0.82), in: RoundedRectangle(cornerRadius: 18))
        .overlay(
            RoundedRectangle(cornerRadius: 18)
                .stroke(.white.opacity(0.15), lineWidth: 1)
        )
        .foregroundStyle(.white)
    }

    private var iconName: String {
        switch model.status {
        case .denied: return "camera.fill"
        case .interrupted: return "pause.circle"
        case .failed: return "exclamationmark.triangle"
        default: return "camera.viewfinder"
        }
    }
}

struct CalibrationSheet: View {
    @ObservedObject var model: AppModel
    let prompt: CalibrationPrompt
    @Environment(\.dismiss) private var dismiss
    @State private var distanceText = ""
    @State private var inputError: String?

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    Text(prompt.purpose == .monocularTape
                         ? "Монокуляр гүний коэффициентийг камерын линзээс дэлгэцийн төвд ойрхон цэг хүртэл туузаар хэмжсэн зайд тохируулна. 2–3 цэгээр хэмжих нь илүү тогтвортой."
                         : "LiDAR-ийн заалтыг камерын линзээс дэлгэцийн төвд ойрхон цэг хүртэлх туузаар хэмжсэн зайтай харьцуулна. Энэ нь зөвхөн шалгалт бөгөөд коэффициент хадгалахгүй.")
                        .font(.callout)
                        .foregroundStyle(.secondary)

                    VStack(alignment: .leading, spacing: 6) {
                        Text("Таамагласан гүн (Z)")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Text(MongolianLabels.meters(prompt.predictedDepthM))
                            .font(.system(.title2, design: .monospaced).weight(.semibold))
                    }
                    .padding(12)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(Color.secondary.opacity(0.1), in: RoundedRectangle(cornerRadius: 10))

                    VStack(alignment: .leading, spacing: 8) {
                        Text("Туузаар хэмжсэн зай (метр)")
                            .font(.caption.weight(.semibold))
                        TextField("Жишээ: 1.25", text: $distanceText)
                            .keyboardType(.decimalPad)
                            .textFieldStyle(.roundedBorder)
                        if let inputError {
                            Text(inputError)
                                .font(.caption)
                                .foregroundStyle(.red)
                        }
                        Button {
                            addSample()
                        } label: {
                            Label("Хэмжилт нэмэх", systemImage: "plus.circle.fill")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(model.calibrationSampleAdded)
                    }

                    if !model.calibrationSamples.isEmpty {
                        VStack(alignment: .leading, spacing: 5) {
                            Text("Энэ сессийн дээж: \(model.calibrationSamples.count)")
                                .font(.caption.weight(.semibold))
                            ForEach(Array(model.calibrationSamples.enumerated()), id: \.offset) { index, sample in
                                Text("\(index + 1). \(MongolianLabels.meters(sample.predictedDepthM)) → \(MongolianLabels.meters(sample.trueDistanceM))")
                                    .font(.caption2.monospacedDigit())
                                    .foregroundStyle(.secondary)
                            }
                        }
                    }

                    if prompt.purpose == .monocularTape, let scale = model.calibrationScale {
                        Label(
                            "Хадгалсан коэффициент: \(String(format: "%.3f", scale))",
                            systemImage: "checkmark.seal.fill"
                        )
                        .font(.callout.weight(.semibold))
                        .foregroundStyle(.green)
                    }

                    if prompt.purpose == .lidarVerification,
                       let error = model.lastCalibrationErrorPercent {
                        Label(
                            "Алдаа: \(MongolianLabels.percent(error))",
                            systemImage: abs(error) <= 3 ? "checkmark.circle.fill" : "exclamationmark.triangle.fill"
                        )
                        .font(.callout.weight(.semibold))
                        .foregroundStyle(abs(error) <= 3 ? .green : .orange)
                    }

                    HStack {
                        Button("Дуусгах") {
                            model.finishCalibration()
                            dismiss()
                        }
                        .buttonStyle(.bordered)
                        Spacer()
                        if model.calibrationSampleAdded {
                            Button("Дараагийн цэг") {
                                model.continueCalibration()
                                dismiss()
                            }
                            .buttonStyle(.borderedProminent)
                        }
                    }
                }
                .padding(20)
            }
            .navigationTitle(prompt.purpose == .monocularTape
                             ? "Зай тохируулах"
                             : "LiDAR шалгах")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Хаах") {
                        model.finishCalibration()
                        dismiss()
                    }
                }
            }
        }
    }

    private func addSample() {
        let normalized = distanceText
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: ",", with: ".")
        guard let distance = Double(normalized), distance.isFinite, distance > 0 else {
            inputError = "0-ээс их тоо оруулна уу."
            return
        }
        inputError = nil
        model.addCalibrationSample(trueDistanceM: distance)
    }
}

struct ClassPickerSheet: View {
    @ObservedObject var model: AppModel
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List {
                Section {
                    if model.availableClasses.isEmpty {
                        Text("Экспортлосон ангилал олдсонгүй. scripts/export_coreml.py-г дахин ажиллуулна уу.")
                            .font(.callout)
                    } else {
                        ForEach(model.availableClasses, id: \.self) { name in
                            Button {
                                model.toggleClass(name)
                            } label: {
                                HStack {
                                    Text(MongolianLabels.className(name))
                                    Spacer()
                                    if model.selectedClasses.contains(name) {
                                        Image(systemName: "checkmark.circle.fill")
                                            .foregroundStyle(Color.accentColor)
                                    } else {
                                        Image(systemName: "circle")
                                            .foregroundStyle(.secondary)
                                    }
                                }
                            }
                            .foregroundStyle(.primary)
                        }
                    }
                } footer: {
                    Text("Зөвхөн Core ML загварт экспортлосон ангиллыг сонгоно. Шинэ ангилал нэмэхийн тулд загварыг дахин экспортлох шаардлагатай.")
                }
            }
            .navigationTitle("Ангилал")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Дуусгах") { dismiss() }
                }
            }
        }
    }
}
