import ARKit
import OVM3DCore
import SwiftUI
import UIKit

@MainActor
enum SnapshotRenderer {
    // VERIFY-ON-MAC: ARSCNView.snapshot and ImageRenderer coordinate spaces.
    static func render(
        sceneView: ARSCNView?,
        update: FrameUpdate,
        mode: MeasurementMode,
        showDepthPreview: Bool
    ) -> UIImage? {
        let viewSize = sceneView?.bounds.size
            ?? CGSize(
                width: CGFloat(update.imageSize.width),
                height: CGFloat(update.imageSize.height)
            )
        guard viewSize.width >= 1, viewSize.height >= 1 else { return nil }
        let pixelViewSize = PixelSize(
            width: Int(viewSize.width.rounded()),
            height: Int(viewSize.height.rounded())
        )
        guard let mapper = try? AspectFillMapper(
            viewSize: pixelViewSize,
            imageSize: update.imageSize
        ) else {
            return sceneView?.snapshot()
        }
        let content = MeasurementOverlay(
            update: update,
            mapper: mapper,
            mode: mode,
            showDepthPreview: showDepthPreview
        )
        .frame(width: viewSize.width, height: viewSize.height)
        .background(Color.clear)

        let renderer = ImageRenderer(content: content)
        renderer.scale = UIScreen.main.scale
        renderer.isOpaque = false
        let overlay = renderer.uiImage
        let camera = sceneView?.snapshot()
        let outputSize = camera?.size ?? viewSize
        guard outputSize.width >= 1, outputSize.height >= 1 else { return overlay }

        let format = UIGraphicsImageRendererFormat.default()
        format.scale = camera?.scale ?? UIScreen.main.scale
        format.opaque = true
        let compositor = UIGraphicsImageRenderer(size: outputSize, format: format)
        return compositor.image { context in
            UIColor.black.setFill()
            context.fill(CGRect(origin: .zero, size: outputSize))
            camera?.draw(in: CGRect(origin: .zero, size: outputSize))
            overlay?.draw(in: CGRect(origin: .zero, size: outputSize))
        }
    }
}
