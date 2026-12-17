import OVM3DCore
import SwiftUI

enum MongolianLabels {
    static func className(_ raw: String) -> String {
        switch raw.lowercased() {
        case "cup": return "Аяга"
        case "phone": return "Утас"
        case "laptop": return "Зөөврийн компьютер"
        case "bottle": return "Лонх"
        case "book": return "Ном"
        case "keyboard": return "Гар"
        default: return raw
        }
    }

    static func meters(_ value: Double) -> String {
        String(format: "%.2f м", value)
    }

    static func centimeters(_ value: Double) -> String {
        String(format: "%.0f см", value)
    }

    static func size(widthCM: Double, heightCM: Double) -> String {
        "\(centimeters(widthCM)) × \(centimeters(heightCM))"
    }

    static func delta(_ value: Double) -> String {
        String(format: "%+.2f м", value)
    }

    static func percent(_ value: Double) -> String {
        String(format: "%+.1f %%", value)
    }
}

enum OverlayPalette {
    static let colors: [Color] = [
        Color(red: 0.2, green: 0.9, blue: 1.0),
        Color(red: 0.4, green: 1.0, blue: 0.5),
        Color(red: 1.0, green: 0.85, blue: 0.25),
        Color(red: 1.0, green: 0.55, blue: 0.25),
        Color(red: 1.0, green: 0.45, blue: 0.7),
        Color(red: 0.7, green: 0.6, blue: 1.0),
    ]

    static func color(for trackID: Int) -> Color {
        let index = abs(trackID) % colors.count
        return colors[index]
    }
}

struct MeasurementOverlay: View {
    let update: FrameUpdate
    let mapper: AspectFillMapper
    let mode: MeasurementMode
    let showDepthPreview: Bool

    var body: some View {
        ZStack(alignment: .topLeading) {
            if showDepthPreview, let preview = update.depthPreview {
                Image(decorative: preview, scale: 1, orientation: .up)
                    .resizable()
                    .scaledToFill()
                    .frame(
                        width: CGFloat(mapper.viewSize.width),
                        height: CGFloat(mapper.viewSize.height)
                    )
                    .clipped()
                    .opacity(0.55)
            }
            Canvas { context, _ in
                drawPairs(context: &context)
                drawRuler(context: &context)
            }
            if mode != .ruler {
                ForEach(update.objects, id: \.trackID) { object in
                    objectBox(object)
                }
            }
        }
        .frame(
            width: CGFloat(mapper.viewSize.width),
            height: CGFloat(mapper.viewSize.height)
        )
        .allowsHitTesting(false)
    }

    @ViewBuilder
    private func objectBox(_ object: ObjectMeasurement) -> some View {
        let rect = mapper.viewBox(fromImage: object.box)
        let color = OverlayPalette.color(for: object.trackID)
        let viewWidth = Double(mapper.viewSize.width)
        let viewHeight = Double(mapper.viewSize.height)
        let centerX = min(max(rect.center.x, 2), max(2, viewWidth - 2))
        let centerY = min(max(rect.center.y, 2), max(2, viewHeight - 2))
        let labelX = min(max(rect.center.x, 86), max(86, viewWidth - 86))
        let labelY = rect.y1 > 58 ? rect.y1 - 8 : min(rect.y2 + 20, viewHeight - 20)
        Rectangle()
            .stroke(color, lineWidth: 2)
            .frame(width: CGFloat(max(1, rect.width)), height: CGFloat(max(1, rect.height)))
            .position(x: CGFloat(centerX), y: CGFloat(centerY))
        VStack(alignment: .leading, spacing: 2) {
            Text("#\(object.trackID) \(MongolianLabels.className(object.label))")
                .font(.caption2.weight(.bold))
            Text(MongolianLabels.meters(object.geometry.distanceM))
                .font(.caption2.monospacedDigit())
            Text(MongolianLabels.size(
                widthCM: object.geometry.widthCM,
                heightCM: object.geometry.heightCM
            ))
            .font(.caption2.monospacedDigit())
            .foregroundStyle(.white.opacity(0.85))
            Text(String(
                format: "X %.2f · Y %.2f · Z %.2f м",
                object.geometry.x,
                object.geometry.y,
                object.geometry.z
            ))
            .font(.caption2.monospacedDigit())
            .foregroundStyle(.white.opacity(0.65))
        }
        .foregroundStyle(.white)
        .padding(.horizontal, 6)
        .padding(.vertical, 4)
        .background(.black.opacity(0.65), in: RoundedRectangle(cornerRadius: 5))
        .fixedSize()
        .position(x: CGFloat(labelX), y: CGFloat(max(24, labelY)))
    }

    private func drawPairs(context: inout GraphicsContext) {
        guard mode != .ruler else { return }
        for pair in update.pairs {
            guard pair.ids.count == 2,
                  let first = update.objects.first(where: { $0.trackID == pair.ids[0] }),
                  let second = update.objects.first(where: { $0.trackID == pair.ids[1] }) else {
                continue
            }
            let a = mapper.viewPoint(fromImage: first.box.center)
            let b = mapper.viewPoint(fromImage: second.box.center)
            let aPoint = CGPoint(x: CGFloat(a.x), y: CGFloat(a.y))
            let bPoint = CGPoint(x: CGFloat(b.x), y: CGFloat(b.y))
            var path = Path()
            path.move(to: aPoint)
            path.addLine(to: bPoint)
            context.stroke(
                path,
                with: .color(pair.isNear ? .red.opacity(0.9) : .white.opacity(0.65)),
                style: StrokeStyle(lineWidth: pair.isNear ? 2 : 1.2, dash: [5, 4])
            )
            let midpoint = CGPoint(
                x: (aPoint.x + bPoint.x) / 2,
                y: (aPoint.y + bPoint.y) / 2
            )
            context.draw(
                Text(MongolianLabels.meters(pair.distanceM))
                    .font(.caption2.monospacedDigit())
                    .foregroundColor(pair.isNear ? .red : .white),
                at: midpoint
            )
        }
    }

    private func drawRuler(context: inout GraphicsContext) {
        guard mode != .object, let aPoint = update.rulerA else { return }
        let a = mapper.viewPoint(fromImage: aPoint)
        let aCG = CGPoint(x: CGFloat(a.x), y: CGFloat(a.y))
        let radius: CGFloat = 5
        context.fill(
            Path(ellipseIn: CGRect(
                x: aCG.x - radius,
                y: aCG.y - radius,
                width: 10,
                height: 10
            )),
            with: .color(.yellow)
        )
        context.draw(
            Text("A").font(.caption.bold()).foregroundColor(.yellow),
            at: CGPoint(x: aCG.x + 10, y: aCG.y - 10)
        )
        guard let bPoint = update.rulerB else { return }
        let b = mapper.viewPoint(fromImage: bPoint)
        let bCG = CGPoint(x: CGFloat(b.x), y: CGFloat(b.y))
        var line = Path()
        line.move(to: aCG)
        line.addLine(to: bCG)
        context.stroke(
            line,
            with: .color(.yellow),
            style: StrokeStyle(lineWidth: 2, dash: [7, 3])
        )
        context.fill(
            Path(ellipseIn: CGRect(
                x: bCG.x - radius,
                y: bCG.y - radius,
                width: 10,
                height: 10
            )),
            with: .color(.yellow)
        )
        context.draw(
            Text("B").font(.caption.bold()).foregroundColor(.yellow),
            at: CGPoint(x: bCG.x + 10, y: bCG.y - 10)
        )
        if let ruler = update.ruler {
            let midpoint = CGPoint(x: (aCG.x + bCG.x) / 2, y: (aCG.y + bCG.y) / 2)
            context.draw(
                Text(MongolianLabels.meters(ruler.pair.distanceM))
                    .font(.caption.weight(.bold).monospacedDigit())
                    .foregroundColor(.yellow),
                at: CGPoint(x: midpoint.x, y: midpoint.y - 14)
            )
        }
    }
}
