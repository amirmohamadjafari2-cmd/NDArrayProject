import java.util.Arrays;

/**
 * Demonstration and test runner for NDArray assign, read, offset calculation,
 * and exception handling.
 */
public class Main {

    public static void main(String[] args) {
        NDArray arr3D = new NDArray(2, 3, 4);
        System.out.println("Shape: " + Arrays.toString(arr3D.getShape()));
        System.out.println("Strides: " + Arrays.toString(arr3D.getStrides()));
        System.out.println("Total size: " + arr3D.getTotalSize());
        System.out.println();

        int[][] coords = {
                {0, 0, 0},
                {0, 1, 2},
                {1, 0, 0},
                {1, 2, 3}
        };
        int[] values = {10, 20, 30, 40};

        for (int i = 0; i < coords.length; i++) {
            arr3D.assign(values[i], coords[i]);
            int offset = arr3D.calculateOffset(coords[i]);
            System.out.printf("assign(%d, %s) -> Offset = %d%n",
                    values[i], Arrays.toString(coords[i]), offset);
        }

        System.out.println();

        for (int[] coord : coords) {
            int offset = arr3D.calculateOffset(coord);
            int val = arr3D.read(coord);
            System.out.printf("read(%s) [Offset = %d] -> Value = %d%n",
                    Arrays.toString(coord), offset, val);
        }

        System.out.println("\n--- Exception Tests ---");

        try {
            arr3D.read(0, 1);
        } catch (IllegalArgumentException ex) {
            System.out.println("Dimension count error: " + ex.getMessage());
        }

        try {
            arr3D.assign(99, 2, 0, 0);
        } catch (IndexOutOfBoundsException ex) {
            System.out.println("Index out of bounds error: " + ex.getMessage());
        }

        try {
            arr3D.read((int[]) null);
        } catch (IllegalArgumentException ex) {
            System.out.println("Null indices error: " + ex.getMessage());
        }

        try {
            new NDArray(2, -1, 3);
        } catch (IllegalArgumentException ex) {
            System.out.println("Constructor shape error: " + ex.getMessage());
        }
    }
}