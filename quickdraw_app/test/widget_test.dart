import 'package:flutter_test/flutter_test.dart';
import 'package:quickdraw_app/main.dart';

void main() {
  testWidgets('QuickDrawApp renders drawing screen',
      (WidgetTester tester) async {
    await tester.pumpWidget(const QuickDrawApp());
    // App bar title should be present
    expect(find.text('Quick, Draw!'), findsOneWidget);
  });
}
